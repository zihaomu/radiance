// Qwen4 quality path, wave32 only. One group per CTA, K and V in separate CTAs.
// Output is physically packed, then decoded to a transient BF16 attention view.
// The reference cache is immutable. This is not a memory or throughput benchmark.
#include <hip/hip_runtime.h>
#include "r4d_kv_i4r.h"

#include "device_codec.h"
namespace {
using namespace sealcodec;
struct View {
    uint8_t *rows, *means;
    uint16_t *cache;
    int *inverse;
    int len, stride, group, bms;
};

__global__ void seal(View v, const uint16_t *original, const int *pages) {
    __shared__ float sums[16][256];
    const int lane=threadIdx.x%32, row=threadIdx.x/32, role=blockIdx.y;
    const int group=blockIdx.x, token=group*v.group+row, col=lane*8;
    if (group*v.group+v.group>v.len) return;
    const int src=4*pages[token/4]+token%4;
    float x[8];
    for(int j=0;j<8;j++) x[j]=fp(original[src*512+role*256+col+j]);
    uint8_t *rec=v.means+group*272;
    encode_group(x,sums,v.group,role,v.stride,v.rows+token*v.stride,
                 v.bms?((uint32_t*)rec+role*32+lane):nullptr,
                 v.bms?((uint16_t*)(rec+256)+role):nullptr);
    if(v.bms && !row && !role && lane<3) ((uint32_t*)(rec+260))[lane]=0;
}

__global__ void expand(View v, const uint16_t *original, const int *pages) {
    const int lane=threadIdx.x%32, token=blockIdx.x*8+threadIdx.x/32, role=blockIdx.y;
    if(token>=v.len) return;
    const int col=role*256+lane*8, src=4*pages[token/4]+token%4;
    if(!role && !lane && !(token%4)) v.inverse[pages[token/4]]=token/4;
    // Keep logical and cold pages in adjacent address ranges. No tail padding is read.
    for(int j=0;j<8;j++) v.cache[token*512+col+j]=original[src*512+col+j];
    int group=token/v.group;
    if((group+1)*v.group>v.len) return;
    const uint8_t *row=v.rows+token*v.stride;
    const int bits=(role && v.stride==196) ? 2 : 4;
    const uint32_t w=bits==2 ? ((const uint16_t*)(row+128))[lane] :
                               ((const uint32_t*)row)[role*32+lane];
    const float sc=float(__builtin_bit_cast(__fp16,((const uint16_t*)(row+v.stride-4))[role]));
    const uint8_t *rec=v.means+group*272;
    uint32_t m=v.bms ? ((const uint32_t*)rec)[role*32+lane] : 0;
    float ms=v.bms ? fp(((const uint16_t*)(rec+256))[role]) : 0;
    float x[8];
    for(int j=0;j<8;j++) {
        int c=(w>>(bits*j))&((1<<bits)-1);
        c-=((c>>(bits-1))<<bits);
        int mc=int((m>>(j*4))&15)-8;
        x[j]=(c+.5f)*sc+mc*ms;
    }
    r4d_fwht_wave<256>(x,lane);
    r4d_i4r::flip<8>(x,r4d_i4r::sign_bits(lane*8,8));
    const int base=((v.len+3)/4*4+token)*512;
    for(int j=0;j<8;j++) v.cache[base+col+j]=bf(x[j]*.0625f);
}

__global__ void route(View v, const int *src, int *out, const int *used, int pitch,
                      int start, int sink, int tail) {
    const int row=blockIdx.x, n=(used[row]+3)/4;
    for(int j=threadIdx.x;j<n;j+=blockDim.x) {
        const int page=v.inverse[src[row*pitch+j]];
        const int until=(page*4/v.group+1)*v.group;
        const bool cold=page*4>=sink && until<=start+row+1-tail;
        out[row*pitch+j]=page+(cold ? (v.len+3)/4 : 0);
    }
}
} // namespace

// The diagnostic caller owns scratch for two BF16 views and the packed and mapping planes.
extern "C" int seal_launch(void *stream, int kind, int protect, int len, int nrow, int pitch,
                          const uint16_t *original, const int *pages, const int *src, const int *used,
                          uint16_t *cache, int *out, int *inv, uint8_t *raw, uint8_t *means) {
    hipStream_t s=(hipStream_t)stream;
    int group=kind=='E' || kind=='A' || kind=='C' ? 4 : 16;
    View v{raw,means,cache,inv,len,kind<='B' ? 260 : 196,group,kind=='B'||kind=='D'||kind=='E'};
    hipLaunchKernelGGL(seal,dim3((len+group-1)/group,2),dim3(group*32),0,s,v,original,pages);
    hipLaunchKernelGGL(expand,dim3((len+7)/8,2),dim3(256),0,s,v,original,pages);
    hipLaunchKernelGGL(route,dim3(nrow),dim3(256),0,s,v,src,out,used,pitch,len-nrow,
                       protect?128:0,protect?256:0);
    return hipGetLastError()==hipSuccess ? 0 : -1;
}

// Diagnostic gather uses a bounded staging buffer. Only logical groups referenced by
// this step are copied out. Page ids are resolved through the original BF16 table.
__global__ static void gather_groups(const uint16_t *pool, const int *pages, const int *groups,
                                     int visible, uint16_t *dst) {
    const int token=groups[blockIdx.x/16]*16+blockIdx.x%16;
    const int col=threadIdx.x;
    auto out=reinterpret_cast<uint4*>(dst)+blockIdx.x*64;
    if(token>=visible) { out[col]=make_uint4(0,0,0,0); return; }
    const int physical=pages[token/4]*4+token%4;
    out[col]=reinterpret_cast<const uint4*>(pool)[size_t(physical)*64+col];
}

extern "C" int seal_gather_trace(void *stream, const uint16_t *pool, const int *pages,
                                 const int *ids, int ng, int visible, uint16_t *out) {
    hipLaunchKernelGGL(gather_groups,dim3(ng*16),dim3(64),0,(hipStream_t)stream,
                       pool,pages,ids,visible,out);
    return hipGetLastError()==hipSuccess?0:-1;
}
