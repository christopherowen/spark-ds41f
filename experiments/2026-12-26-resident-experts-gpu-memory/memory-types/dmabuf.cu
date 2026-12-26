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

// Can the drive write through a CPU mapping of L2-cached GPU memory, and does the GPU then see the new bytes?
int main(int argc,char**argv){
  const size_t MiB=1<<20,big=512*MiB,W=12*MiB; uint32_t* sink; CK(cudaMalloc(&sink,4)); uint64_t* acc; CK(cudaMalloc(&acc,8));
  int fd=open(argv[1],O_RDONLY|O_DIRECT); void* ref; if(posix_memalign(&ref,65536,64*MiB)) return 1; for(size_t o=0;o<64*MiB;){ ssize_t g=pread(fd,(char*)ref+o,64*MiB-o,o); if(g<=0) return 2; o+=g; }
  for(int kind=0;kind<2;kind++){ CUdeviceptr v=0; const char* name=kind?"cuMemCreate(DEVICE)":"cudaMalloc"; CUresult r=CUDA_SUCCESS;
    if(kind){ CUmemAllocationProp ap; memset(&ap,0,sizeof ap); ap.type=CU_MEM_ALLOCATION_TYPE_PINNED; ap.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR; ap.location.type=CU_MEM_LOCATION_TYPE_DEVICE; CUmemGenericAllocationHandle h; r=cuMemCreate(&h,big,&ap,0); if(!r) r=cuMemAddressReserve(&v,big,0,0,0); if(!r) r=cuMemMap(v,big,0,h,0); CUmemAccessDesc a; memset(&a,0,sizeof a); a.location.type=CU_MEM_LOCATION_TYPE_DEVICE; a.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE; if(!r) r=cuMemSetAccess(v,big,&a,1); }
    else { void* p; CK(cudaMalloc(&p,big)); v=(CUdeviceptr)p; }
    if(r){ printf("%s: allocate %d\n",name,r); continue; }
    CK(cudaMemset((void*)v,3,big)); CK(cudaDeviceSynchronize());
    int buf=-1; r=cuMemGetHandleForAddressRange(&buf,v,big,CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,0); if(r){ printf("%s: export %d\n",name,r); continue; }
    char* c=(char*)mmap(0,big,PROT_READ|PROT_WRITE,MAP_SHARED,buf,0); if(c==MAP_FAILED){ printf("%s: mmap %s\n",name,strerror(errno)); continue; }
    printf("%s: exported and mapped; first byte seen by the CPU %d\n",name,c[0]); fflush(stdout);
    int e=uring_reg(c,64*MiB); ssize_t g=pread(fd,c,W,0); int en=errno; printf("%s: io_uring register %s, O_DIRECT read %zd %s\n",name,e?strerror(-e):"ok",g,g<0?strerror(en):""); fflush(stdout);
    for(int how=0;how<2;how++){ if(!how&&g<=0) continue; int wrong=0; double t=0; for(int it=0;it<24;it++){ size_t off=(it%5)*W; uint64_t w=0,z=0,got; for(size_t i=0;i<W/4;i++) w+=((uint32_t*)((char*)ref+off))[i];
        rd_reg<<<96,256>>>((const uint4*)v,W,8,sink); CK(cudaDeviceSynchronize()); auto t0=std::chrono::steady_clock::now();
        if(how) memcpy(c,(char*)ref+off,W); else for(size_t o=0;o<W;){ ssize_t k=pread(fd,c+o,W-o,off+o); if(k<=0) return 3; o+=k; }
        __sync_synchronize(); t+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        CK(cudaMemcpy(acc,&z,8,cudaMemcpyHostToDevice)); sum32<<<96,256>>>((const uint32_t*)v,W/4,acc); CK(cudaMemcpy(&got,acc,8,cudaMemcpyDeviceToHost)); wrong+=got!=w; }
      printf("%s: %s writes, wrong sums on the GPU %d/24, %.1f GB/s\n",name,how?"CPU":"drive",wrong,24.0*W/t/1e9); fflush(stdout); } }
}
