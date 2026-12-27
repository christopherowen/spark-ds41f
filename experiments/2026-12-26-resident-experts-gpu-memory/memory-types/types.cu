// Read rate of cudaMalloc against cudaHostAlloc memory on GB10: register loads and bulk (TMA engine) copies.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <vector>
#include <cuda.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/io_uring.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <errno.h>
#include <functional>
#include <string>
#define CK(x) do{cudaError_t e=(x); if(e){printf("%s: %s\n",#x,cudaGetErrorString(e));exit(1);}}while(0)
constexpr size_t STEP=8192;
__global__ void rd_reg(const uint4* p,size_t bytes,int reps,uint32_t* sink){
  size_t per=bytes/gridDim.x; uint32_t a=0;
  for(int r=0;r<reps;r++){
    size_t b=(blockIdx.x+(size_t)r*37)%gridDim.x; const uint4* q=p+b*per/16;
    for(size_t o=0;o<per/16;o+=1024) for(int j=0;j<4;j++){ uint4 v=q[o+j*256+threadIdx.x]; a^=v.x^v.y^v.z^v.w; }
  }
  if(a==0x12345678u) *sink=a;
}
__global__ void rd_bulk(const uint4* p,size_t bytes,int reps,uint32_t* sink){
  __shared__ alignas(128) uint8_t buf[4][STEP]; __shared__ uint64_t mb[4];
  if(threadIdx.x) return;
  uint32_t n=0; for(int i=0;i<4;i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"((uint32_t)__cvta_generic_to_shared(&mb[i])),"r"(1):"memory");
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
  size_t per=bytes/gridDim.x; uint32_t ph[4]={0,0,0,0}; bool used[4]={0,0,0,0};
  auto wait=[&](int s){ uint32_t m=(uint32_t)__cvta_generic_to_shared(&mb[s]); int ok=0; while(!ok) asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.s32 %0, 1, 0, q; }":"=r"(ok):"r"(m),"r"(ph[s]):"memory"); ph[s]^=1; };
  for(int r=0;r<reps;r++){
    size_t b=(blockIdx.x+(size_t)r*37)%gridDim.x; const uint8_t* q=(const uint8_t*)p+b*per;
    for(size_t o=0;o<per;o+=STEP){ int s=n++&3; if(used[s]) wait(s); used[s]=true;
      uint32_t m=(uint32_t)__cvta_generic_to_shared(&mb[s]), d=(uint32_t)__cvta_generic_to_shared(buf[s]);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(m),"r"((int)STEP):"memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(d),"l"(q+o),"r"((int)STEP),"r"(m):"memory"); }
  }
  for(int s=0;s<4;s++) if(used[s]) wait(s);
  if(buf[0][5]==251&&buf[1][7]==3&&buf[2][9]==77&&buf[3][11]==91) *sink=1;
}

__global__ void sum32(const uint32_t* p,size_t n,uint64_t* out){ uint64_t a=0; for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) a+=p[i]; atomicAdd((unsigned long long*)out,(unsigned long long)a); }
static int uring_reg(void* p,size_t n){ io_uring_params pr; memset(&pr,0,sizeof pr); int fd=syscall(__NR_io_uring_setup,8,&pr); if(fd<0) return -errno; iovec v{p,n}; int r=syscall(__NR_io_uring_register,fd,IORING_REGISTER_BUFFERS,&v,1); int e=r<0?-errno:0; close(fd); return e; }
int main(int argc,char**argv){
  const size_t MiB=1<<20, big=960*MiB; uint32_t* sink; cudaDeviceProp dp; CK(cudaGetDeviceProperties(&dp,0));
  printf("pageable %d hostPageTables %d integrated %d directManagedFromHost %d concurrentManaged %d page %ld\n",dp.pageableMemoryAccess,dp.pageableMemoryAccessUsesHostPageTables,dp.integrated,dp.directManagedMemAccessFromHost,dp.concurrentManagedAccess,sysconf(_SC_PAGESIZE));
  CK(cudaMalloc(&sink,4)); uint64_t* acc; CK(cudaMalloc(&acc,8));
  struct A{std::string n; void* p; bool cpu;}; std::vector<A> as; void* p;
  CK(cudaMalloc(&p,big)); as.push_back({"cudaMalloc",p,false});
  CK(cudaHostAlloc(&p,big,0)); as.push_back({"cudaHostAlloc",p,true});
  if(cudaMallocManaged(&p,big)==cudaSuccess) as.push_back({"cudaMallocManaged",p,true});
  p=mmap(0,big+2*MiB,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); p=(void*)(((uintptr_t)p+2*MiB-1)&~(2*MiB-1)); madvise(p,big,MADV_HUGEPAGE); memset(p,1,big);
  if(dp.pageableMemoryAccess) as.push_back({"mmap+THP (ATS)",p,true});
  void* q=mmap(0,big+2*MiB,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); q=(void*)(((uintptr_t)q+2*MiB-1)&~(2*MiB-1)); madvise(q,big,MADV_HUGEPAGE); memset(q,1,big);
  { cudaError_t e=cudaHostRegister(q,big,cudaHostRegisterMapped); void* d=0; if(!e) e=cudaHostGetDevicePointer(&d,q,0); if(!e) as.push_back({"mmap+cudaHostRegister",d,true}); else printf("cudaHostRegister: %s\n",cudaGetErrorString(e)); }
  for(int kind=0;kind<2;kind++){ CUmemAllocationProp ap; memset(&ap,0,sizeof ap); ap.type=CU_MEM_ALLOCATION_TYPE_PINNED; ap.location.type=kind?CU_MEM_LOCATION_TYPE_DEVICE:CU_MEM_LOCATION_TYPE_HOST_NUMA; ap.location.id=0;
    CUmemGenericAllocationHandle h; CUdeviceptr v=0; CUresult r=cuMemCreate(&h,big,&ap,0); if(!r) r=cuMemAddressReserve(&v,big,0,0,0); if(!r) r=cuMemMap(v,big,0,h,0);
    CUmemAccessDesc ad[2]; ad[0].location.type=CU_MEM_LOCATION_TYPE_DEVICE; ad[0].location.id=0; ad[0].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE; ad[1]=ad[0]; ad[1].location.type=kind?CU_MEM_LOCATION_TYPE_HOST:CU_MEM_LOCATION_TYPE_HOST_NUMA; ad[1].location.id=0;
    CUresult r1=r?r:cuMemSetAccess(v,big,&ad[0],1); CUresult r2=(!r1&&kind)?cuMemSetAccess(v,big,&ad[1],1):r1;
    printf("VMM %s: map %d device access %d host access %d\n",kind?"DEVICE":"HOST_NUMA",r,r1,r2);
    if(!r1) as.push_back({kind?"VMM DEVICE":"VMM HOST_NUMA",(void*)v,kind?!r2:true}); }
  int pick=argc>2?atoi(argv[2]):0; if(pick>=(int)as.size()) return 9; { A keep=as[pick]; as.clear(); as.push_back(keep); } printf("== %s\n",as[0].n.c_str()); fflush(stdout); CK(cudaMemset(as[0].p,3,big)); CK(cudaDeviceSynchronize()); printf("memset ok\n"); fflush(stdout);
  auto rate=[&](const A&a,bool bulk,size_t set,int reps,int segs){ std::vector<double> v; for(int k=0;k<5;k++){ auto t=std::chrono::steady_clock::now(); for(int s=0;s<segs;s++){ const uint4* b=(const uint4*)((char*)a.p+(size_t)s*set); if(bulk) rd_bulk<<<96,1>>>(b,set,reps,sink); else rd_reg<<<96,256>>>(b,set,reps,sink);} CK(cudaDeviceSynchronize()); double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count(); if(k) v.push_back((double)set*reps*segs/dt/1e9);} std::sort(v.begin(),v.end()); return v[v.size()/2]; };
  int fd=argc>1?open(argv[1],O_RDONLY|O_DIRECT):-1; if(fd<0) printf("no direct file\n");
  void* ref; posix_memalign(&ref,65536,64*MiB); if(fd>=0) { for(size_t o=0;o<64*MiB;) { ssize_t g=pread(fd,(char*)ref+o,64*MiB-o,o); if(g<=0){printf("ref read %d\n",errno);break;} o+=g; } }
  uint64_t want=0; for(size_t i=0;i<16*MiB;i++) want+=((uint32_t*)ref)[i];
  for(auto&a:as){ printf("%-24s reg DRAM %6.1f L2 %7.1f 4x %6.1f | bulk DRAM %6.1f L2 %7.1f 4x %6.1f GB/s",a.n.c_str(),rate(a,0,big,1,1),rate(a,0,12*MiB,200,1),rate(a,0,12*MiB,4,80),rate(a,1,big,1,1),rate(a,1,12*MiB,200,1),rate(a,1,12*MiB,4,80));
    if(a.cpu){ int e=uring_reg(a.p,64*MiB); printf(" | io_uring reg %s",e?strerror(-e):"ok");
      if(fd>=0){ int stale=0,fail=0; size_t W=12*MiB; for(int it=0;it<24&&!fail;it++){ // cache old bytes in the L2, let the drive overwrite them, then read on the GPU
          size_t off=(it%5)*W; uint64_t w=0; for(size_t i=0;i<W/4;i++) w+=((uint32_t*)((char*)ref+off))[i];
          rd_reg<<<96,256>>>((const uint4*)a.p,W,8,sink); CK(cudaDeviceSynchronize());
          for(size_t o=0;o<W;){ ssize_t g=pread(fd,(char*)a.p+o,W-o,off+o); if(g<=0){fail=errno?errno:1;break;} o+=g; }
          uint64_t z=0,got; CK(cudaMemcpy(acc,&z,8,cudaMemcpyHostToDevice)); sum32<<<96,256>>>((const uint32_t*)a.p,W/4,acc); CK(cudaMemcpy(&got,acc,8,cudaMemcpyDeviceToHost)); stale+=got!=w; }
        if(fail) printf(" | O_DIRECT %s",strerror(fail)); else printf(" | O_DIRECT ok, wrong sums %d/24",stale); } }
    printf("\n"); fflush(stdout); }
}
