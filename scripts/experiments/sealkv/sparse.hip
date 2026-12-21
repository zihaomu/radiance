// Standalone sparse reader. No expanded historical KV. One wave owns a selected
// group, one lane owns eight channels. Report timings separately from the server.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int PITCH = 258;
struct Input {
    const float *query;
    const uint8_t *packed;
    const uint8_t *means;
    const float *live;
    const int *masks;
    const int *offsets;   // negative denotes -(1+live group index)
    int groups, splits;
    float *tmp, *out;
};
__device__ float sum32(float v) {
    for(int d=1;d<32;d*=2) v+=__shfl_xor(v,d,32);
    return v;
}
template<int BITS>
__device__ void load8(const uint8_t *p, int lane, float scale, float (&x)[8]) {
    const uint32_t w=BITS==4 ? ((const uint32_t*)p)[lane] : ((const uint16_t*)p)[lane];
    #pragma unroll
    for(int i=0;i<8;i++) {
        int c=(w>>(i*BITS))&((1<<BITS)-1);
        c-=((c>>(BITS-1))<<BITS);
        x[i]=(float(c)+.5f)*scale;
    }
}
template<int B, int V, bool MEAN>
__global__ void sparse(Input a) {
    // The group index for a query is independent of physical page order.
    constexpr int stride=V==4 ? 260 : 196;
    const int lane=threadIdx.x%32, group=blockIdx.x*4+threadIdx.x/32;
    const int h=blockIdx.y;
    if(group>=a.groups) return;
    const int mask=a.masks[group], off=a.offsets[group];
    const bool live=off<0;
    float q[8], mv[8]={}, acc[8]={}, bias=0, m=-INFINITY, z=0;
    for(int j=0;j<8;j++) q[j]=a.query[h*256+lane*8+j]*.0625f;
    if (MEAN && !live) {
        const uint8_t *p=a.means+off*272;
        uint32_t kw=((const uint32_t*)p)[lane], vw=((const uint32_t*)p)[32+lane];
        float ks=__uint_as_float(uint32_t(((const uint16_t*)p)[128])<<16);
        float vs=__uint_as_float(uint32_t(((const uint16_t*)p)[129])<<16);
        for(int j=0;j<8;j++) {
            bias+=q[j]*float(int((kw>>(j*4))&15)-8)*ks;
            mv[j]=float(int((vw>>(j*4))&15)-8)*vs;
        }
        bias=sum32(bias);
    }
    #pragma unroll 1
    for(int r=0;r<B;r++) {
        if(!(mask&(1<<r))) continue;
        float k[8],v[8];
        if(live) {
            auto p=a.live+((-1-off)*B+r)*512+lane*8;
            for(int j=0;j<8;j++) { k[j]=p[j]; v[j]=p[256+j]; }
        } else {
            auto p=a.packed+(off*B+r)*stride;
            auto scales=(const __fp16*)(p+stride-4);
            load8<4>(p,lane,float(scales[0]),k);
            load8<V>(p+128,lane,float(scales[1]),v);
        }
        float dot=0;
        for(int j=0;j<8;j++) dot+=q[j]*k[j];
        dot=sum32(dot)+bias;
        float next=fmaxf(m,dot), alpha=expf(m-next), w=expf(dot-next);
        for(int j=0;j<8;j++) acc[j]=alpha*acc[j]+w*v[j];
        z=z*alpha+w;
        m=next;
    }
    auto dst=a.tmp+(h*a.groups+group)*PITCH;
    if(!lane) { dst[256]=m; dst[257]=z; }
    for(int j=0;j<8;j++) dst[lane*8+j]=acc[j]+mv[j]*z;
}

// Each group contributes its own max, denominator and weighted numerator, including
// its selected probability mass times the mean. No contribution from omitted pages.
__global__ void reduce(Input a, int final_pass) {
    const int h=blockIdx.y, ch=threadIdx.x;
    const int n=final_pass?a.splits:a.groups;
    const int first=final_pass?0:int(blockIdx.x)*16;
    const int end=final_pass?n:min(n,first+16);
    auto base=a.tmp+(final_pass?gridDim.y*a.groups*PITCH:0);
    auto src=base+h*n*PITCH;
    float m=-INFINITY,z=0,acc=0;
    for(int i=first;i<end;i++) m=fmaxf(m,src[i*PITCH+256]);
    for(int i=first;i<end;i++) {
        const float w=expf(src[i*PITCH+256]-m);
        z+=w*src[i*PITCH+257];
        acc+=w*src[i*PITCH+ch];
    }
    if(final_pass) a.out[h*256+ch]=acc/z;
    else {
        auto dst=a.tmp+(gridDim.y*a.groups+h*a.splits+blockIdx.x)*PITCH;
        dst[ch]=acc;
        if(!ch) { dst[256]=m; dst[257]=z; }
    }
}
} // namespace

extern "C" int sparse_launch(void *stream, int kind, int groups, int heads, const float *q,
     const uint8_t *rows, const uint8_t *means, const float *live, const int *masks,
     const int *offsets, float *scratch, float *out) {
    if(groups<1 || heads<1 || kind<'A' || kind>'E') return -1;
    hipStream_t s=(hipStream_t)stream;
    Input a{q,rows,means,live,masks,offsets,groups,(groups+15)/16,scratch,out};
    const dim3 grid((groups+3)/4,heads);
    switch(kind) {
        case 'A': hipLaunchKernelGGL((sparse<4,4,false>),grid,dim3(128),0,s,a); break;
        case 'B': hipLaunchKernelGGL((sparse<16,4,true>),grid,dim3(128),0,s,a); break;
        case 'C': hipLaunchKernelGGL((sparse<4,2,false>),grid,dim3(128),0,s,a); break;
        case 'D': hipLaunchKernelGGL((sparse<16,2,true>),grid,dim3(128),0,s,a); break;
        case 'E': hipLaunchKernelGGL((sparse<4,2,true>),grid,dim3(128),0,s,a); break;
    }
    hipLaunchKernelGGL(reduce,dim3(a.splits,heads),dim3(256),0,s,a,0);
    hipLaunchKernelGGL(reduce,dim3(1,heads),dim3(256),0,s,a,1);
    return hipGetLastError()==hipSuccess?0:-1;
}
