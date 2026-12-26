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

static int uring_reg(void* p,size_t n){ io_uring_params pr; memset(&pr,0,sizeof pr); int fd=syscall(__NR_io_uring_setup,8,&pr); if(fd<0) return -errno; iovec v{p,n}; int r=syscall(__NR_io_uring_register,fd,IORING_REGISTER_BUFFERS,&v,1); int e=r<0?-errno:0; close(fd); return e; }

__global__ void cpk(const uint4* s,uint4* d,size_t n){ for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) d[i]=s[i]; }
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }
int main(){
  const size_t MiB=1<<20,big=960*MiB; void *h,*wc,*d; uint32_t* sink; CK(cudaMalloc(&sink,4)); CK(cudaHostAlloc(&h,big,0)); CK(cudaHostAlloc(&wc,big,cudaHostAllocWriteCombined)); CK(cudaMalloc(&d,big)); CK(cudaMemset(h,3,big)); CK(cudaMemset(wc,3,big)); CK(cudaMemset(d,3,big));
  cudaStream_t s0,s1,g; CK(cudaStreamCreate(&s0)); CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&g)); cudaEvent_t ev; CK(cudaEventCreate(&ev));
  auto rd=[&](void*p,size_t set,int reps,int segs){ std::vector<double> v; for(int k=0;k<5;k++){ double t=now(); for(int s=0;s<segs;s++) rd_reg<<<96,256>>>((const uint4*)((char*)p+(size_t)s*set),set,reps,sink); CK(cudaDeviceSynchronize()); v.push_back((double)set*reps*segs/(now()-t)/1e9);} return med(v); };
  printf("write-combined: DRAM %.1f L2 %.1f GB/s\n",rd(wc,big,1,1),rd(wc,12*MiB,200,1));
  for(double m: {0.25,1.0,4.5,9.0,18.0}){ size_t n=(size_t)(m*MiB); std::vector<double> l,q; 
    for(int k=0;k<60;k++){ double t=now(); CK(cudaMemcpyAsync(d,h,n,cudaMemcpyDefault,s0)); double a=now(); CK(cudaEventRecord(ev,s0)); while(cudaEventQuery(ev)==cudaErrorNotReady); l.push_back((now()-t)*1e6); q.push_back((a-t)*1e6); }
    std::vector<double> b1,b2,bk; int c=std::min<int>(64,big/n); for(int k=0;k<7;k++){ double t=now(); for(int i=0;i<c;i++) CK(cudaMemcpyAsync((char*)d+i*n,(char*)h+i*n,n,cudaMemcpyDefault,s0)); CK(cudaStreamSynchronize(s0)); b1.push_back(c*n/(now()-t)/1e9);
      t=now(); for(int i=0;i<c;i++) CK(cudaMemcpyAsync((char*)d+i*n,(char*)h+i*n,n,cudaMemcpyDefault,i&1?s1:s0)); CK(cudaStreamSynchronize(s0)); CK(cudaStreamSynchronize(s1)); b2.push_back(c*n/(now()-t)/1e9);
      t=now(); for(int i=0;i<c;i++) cpk<<<96,256,0,g>>>((const uint4*)((char*)h+i*n),(uint4*)((char*)d+i*n),n/16); CK(cudaStreamSynchronize(g)); bk.push_back(c*n/(now()-t)/1e9); }
    printf("copy %5.2f MiB: one %.0f us (call %.1f us) | batch %.1f, two streams %.1f, kernel %.1f GB/s\n",m,med(l),med(q),med(b1),med(b2),med(bk)); fflush(stdout); }
  { // paced copies at SSD rate while the GPU reads
    for(double pace: {0.0,6.0,12.0}){ double t=now(); int kern=0,cp=0; const size_t n=9*MiB; cudaEvent_t e2; CK(cudaEventCreate(&e2)); for(int i=0;i<40;i++){ rd_reg<<<96,256,0,g>>>((const uint4*)d,big,1,sink); kern++; } CK(cudaEventRecord(e2,g));
      while(cudaEventQuery(e2)==cudaErrorNotReady){ if(pace>0 && cp*(double)n < (now()-t)*pace*1e9){ CK(cudaMemcpyAsync((char*)d+(cp%64)*n,(char*)h+(cp%64)*n,n,cudaMemcpyDefault,s0)); cp++; } }
      double dt=now()-t; CK(cudaStreamSynchronize(s0)); printf("GPU reads %.1f GB/s beside copies at %.1f GB/s\n",kern*(double)big/dt/1e9,cp*(double)n/dt/1e9); } }
  { size_t half=480*MiB; CUdeviceptr v=0; CUresult r=cuMemAddressReserve(&v,2*half,0,0,0); int R[2][3];
    for(int k=0;k<2;k++){ CUmemAllocationProp ap; memset(&ap,0,sizeof ap); ap.type=CU_MEM_ALLOCATION_TYPE_PINNED; ap.location.type=k?CU_MEM_LOCATION_TYPE_HOST_NUMA:CU_MEM_LOCATION_TYPE_DEVICE; ap.location.id=0; CUmemGenericAllocationHandle hd; R[k][0]=cuMemCreate(&hd,half,&ap,0); R[k][1]=cuMemMap(v+k*half,half,0,hd,0); CUmemAccessDesc a[2]; memset(a,0,sizeof a); a[0].location.type=CU_MEM_LOCATION_TYPE_DEVICE; a[0].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE; a[1]=a[0]; a[1].location.type=CU_MEM_LOCATION_TYPE_HOST_NUMA; R[k][2]=cuMemSetAccess(v+k*half,half,a,k?2:1); if(k&&R[k][2]) { int x=cuMemSetAccess(v+k*half,half,a,1); a[1].location.type=CU_MEM_LOCATION_TYPE_HOST; int y=cuMemSetAccess(v+k*half,half,&a[1],1); printf("fallback access device %d host %d\n",x,y);} }
    printf("one range: reserve %d device half %d/%d/%d host half %d/%d/%d\n",r,R[0][0],R[0][1],R[0][2],R[1][0],R[1][1],R[1][2]);
    CK(cudaMemset((void*)v,3,2*half)); CK(cudaDeviceSynchronize()); char*q=(char*)v+half; int e=uring_reg(q,64*MiB); int fd=open("/tmp/mem-type-test/data.bin",O_RDONLY|O_DIRECT); ssize_t g2=pread(fd,q,12*MiB,0); printf("host half: io_uring %s, O_DIRECT %zd %s\n",e?strerror(-e):"ok",g2,g2<0?strerror(errno):"");
    printf("range spanning both: %.1f GB/s; device half L2 %.1f, host half L2 %.1f\n",rd((void*)v,2*half,1,1),rd((void*)v,12*MiB,200,1),rd(q,12*MiB,200,1)); }
}
