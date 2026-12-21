// Experimental B1 Qwen4 cache. A physical page is
// [logical_page:i32 | scales:2xbf16 | 16 mean words | four packed K/V rows].
// A group stripes its 64 mean words over four *logical* pages. Only its first
// page owns the scales. Physical page numbers need not be adjacent.
#include <cstdlib>
#include "rad_plugin.h"
#include "device_codec.h"
#include "r4d_q8.h"

namespace {
using namespace sealcodec;
constexpr int sink=128, header=72, pitch=258;
__device__ int slot_for(int pos,int tail) {
    return pos<sink ? pos : sink+(pos-sink)%(tail+2112);
}
struct Cache {
    uint8_t *pool;
    uint16_t *live;
    const int *positions, *table;
    int n, row_bytes;
    int pages,tail;
    bool striped;
    __device__ int page_bytes() const {
        return row_bytes*4-(!striped && row_bytes!=261 ? 68:0);
    }
    __device__ uint8_t *page(int physical) const { return pool+size_t(physical)*page_bytes(); }
    // Only complete, visible groups get records. 68 available bytes per
    // physical page, 272 per group; the live sequence is B1, non-sliding.
    __device__ uint8_t *record(int logical_page) const {
        return page(pages)+(logical_page/4)*272;
    }
    __device__ uint8_t *logical(int p) const { return page(table[p]); }
};

__global__ void append_live(Cache a, const uint16_t *k, const uint16_t *v, const int *slots) {
    const int i=blockIdx.x, j=threadIdx.x, pos=a.positions[i];
    if (pos<0 || slots[i]<0) return;
    auto dst=a.live+slot_for(pos,a.tail)*512;
    const int role=j>>5,lane=j&31,col=lane*8;
    auto src=(role?v:k)+i*256+col;
    dst+=role*256+col;
    *(uint4*)dst=*(const uint4*)src;
    // Store a short-lived WMMA view. Original BF16 remains authoritative for
    // closing groups and the independent scalar oracle, even on rollback.
    float x[8];
    for(int t=0;t<8;t++) x[t]=fp(src[t]);
    r4d_i4r::flip<8>(x,r4d_i4r::sign_bits(col,8));
    r4d_fwht_wave<256>(x,lane);
    for(int t=0;t<8;t++) ((__fp16*)(dst+(a.tail+2240)*512))[t]=(__fp16)(x[t]*.0625f);
    // The first token of each page publishes its logical id even on reuse.
    if(!j && !(pos%4)) *(int*)a.page(slots[i]/4)=pos/4;
}

__global__ void close_groups(Cache a) {
    __shared__ float sums[16][256];
    const int tail=a.tail;
    const int start=((a.positions[0]-tail)&~15)+int(blockIdx.x)*16;
    if(start<sink || start+16+tail>a.positions[a.n-1]+1) return;
    const int r=threadIdx.x/32, lane=threadIdx.x%32, role=blockIdx.y, word=role*32+lane;
    const bool plain=a.row_bytes==261;
    const int stride=plain?260:a.row_bytes-18;
    auto dst=a.logical((start+r)/4)+(plain || !a.striped?4:header)+(r%4)*stride;
    auto src=a.live+slot_for(start+r,tail)*512+role*256+lane*8;
    float x[8];
    for(int j=0;j<8;j++) x[j]=fp(src[j]);
    uint32_t *mw=nullptr;
    uint16_t *ms=nullptr;
    if(!plain) {
        mw=a.striped ? (uint32_t*)(a.logical(start/4+word/16)+8)+word%16 :
                       (uint32_t*)a.record(start/4)+word;
        ms=(uint16_t*)(a.striped ? a.logical(start/4)+4 : a.record(start/4)+256)+role;
    }
    encode_group(x,sums,16,role,stride,dst,mw,ms);
}

struct Attention {
    Cache cache;
    const uint16_t *query;
    const int *selected, *used;
    int sel_pitch, splits;
    float *result;
    uint16_t *out;
};
template<int BITS>
__device__ void unpack(const uint8_t *x, int lane, float scale, float (&v)[8]) {
    uint32_t word=BITS==4 ? ((const uint32_t*)x)[lane] : ((const uint16_t*)x)[lane];
    for(int j=0;j<8;j++) {
        int c=(word>>(j*BITS))&((1<<BITS)-1);
        c-=((c>>(BITS-1))<<BITS);
        v[j]=(float(c)+.5f)*scale;
    }
}

// A CTA covers a range of the selected pages, four waves cover the four rows.
// Keep protected and rotated values in separate bases until the final reduction.
template<int V,bool Mean=true>
__global__ void attend_pages(Attention a) {
    __shared__ float partial[4][pitch];
    const int lane=threadIdx.x%32, wave=threadIdx.x/32, col=lane*8;
    const int qid=blockIdx.y, t=qid/8, len=a.cache.positions[t]+1;
    const int count=a.used[t], pages=(count+3)/4, split=blockIdx.x;
    const int from=pages*split/a.splits, to=pages*(split+1)/a.splits;
    constexpr int stride=V==2 ? 196 : 260;
    float rawq[8],rq[8],live[8]={},rot[8]={},maxlog=-INFINITY,mass=0;
    for(int j=0;j<8;j++) rawq[j]=rq[j]=fp(a.query[qid*256+col+j])*.0625f;
    const uint32_t signs=r4d_i4r::sign_bits(col,8);
    r4d_i4r::flip<8>(rq,signs);
    r4d_fwht_wave<256>(rq,lane);
    for(float &v:rq) v*=.0625f;
    #pragma unroll 1
    for(int p=from;p<to;p++) {
        if(p*4+wave>=count) break;
        auto page=a.cache.page(a.selected[t*a.sel_pitch+p]);
        const int logical=*(const int*)page;
        const int token=logical*4+wave, group=logical&~3;
        const bool cold=token>=sink && (group+4)*4<=len-a.cache.tail;
        float k[8],v[8],dot=0;
        if(cold) {
            const auto row=page+(Mean && a.cache.striped?header:4)+wave*stride;
            const auto scales=(const __fp16*)(row+stride-4);
            unpack<4>(row,lane,float(scales[0]),k);
            unpack<V>(row+128,lane,float(scales[1]),v);
            if constexpr (Mean) {
                const auto rec=a.cache.record(group);
                auto ms=(const uint16_t*)(a.cache.striped?a.cache.logical(group)+4:rec+256);
                uint32_t mk=a.cache.striped ? ((const uint32_t*)(a.cache.logical(group+lane/16)+8))[lane%16] :
                                              ((const uint32_t*)rec)[lane];
                uint32_t mv=a.cache.striped ? ((const uint32_t*)(a.cache.logical(group+2+lane/16)+8))[lane%16] :
                                              ((const uint32_t*)rec)[32+lane];
                for(int j=0;j<8;j++) {
                    k[j]+=float(int((mk>>(4*j))&15)-8)*fp(ms[0]);
                    v[j]+=float(int((mv>>(4*j))&15)-8)*fp(ms[1]);
                }
            }
            for(int j=0;j<8;j++) dot+=rq[j]*k[j];
        } else {
            auto src=a.cache.live+slot_for(token,a.cache.tail)*512+col;
            for(int j=0;j<8;j++) {
                v[j]=fp(src[256+j]);
                dot+=rawq[j]*fp(src[j]);
            }
        }
        for(int d=1;d<32;d*=2) dot+=__shfl_xor(dot,d,32);
        float next=fmaxf(dot,maxlog), alpha=expf(maxlog-next), w=expf(dot-next);
        for(int j=0;j<8;j++) {
            rot[j]=alpha*rot[j]+(cold?w*v[j]:0);
            live[j]=alpha*live[j]+(cold?0:w*v[j]);
        }
        mass=mass*alpha+w;
        maxlog=next;
    }
    r4d_fwht_wave<256>(rot,lane);
    r4d_i4r::flip<8>(rot,signs);
    for(int j=0;j<8;j++) partial[wave][col+j]=live[j]+rot[j]*.0625f;
    if(!lane) { partial[wave][256]=maxlog; partial[wave][257]=mass; }
    __syncthreads();
    float m=-INFINITY, z=0, acc0=0, acc1=0;
    const int c=threadIdx.x;
    for(int w=0;w<4;w++) m=fmaxf(m,partial[w][256]);
    for(int w=0;w<4;w++) {
        float k=partial[w][257]>0 ? expf(partial[w][256]-m) : 0;
        z+=k*partial[w][257];
        acc0+=k*partial[w][c];
        acc1+=k*partial[w][128+c];
    }
    auto dst=a.result+(qid*a.splits+split)*pitch;
    dst[c]=acc0;
    dst[c+128]=acc1;
    if(!c) { dst[256]=m; dst[257]=z; }
}
template<int Gate>
__global__ void finish(Attention a,const uint16_t *g,uint8_t *codes,float *scales) {
    const int qid=blockIdx.x, lane=threadIdx.x;
    auto src=a.result+qid*a.splits*pitch;
    float m=-INFINITY, z=0, acc[8]={};
    for(int i=0;i<a.splits;i++) m=fmaxf(m,src[i*pitch+256]);
    for(int i=0;i<a.splits;i++) {
        float k=expf(src[i*pitch+256]-m);
        for(int j=0;j<8;j++) acc[j]+=k*src[i*pitch+lane*8+j];
        z+=k*src[i*pitch+257];
    }
    for(int j=0;j<8;j++) {
        const int ch=lane*8+j;
        uint16_t ob=bf(acc[j]/z);
        if constexpr (Gate) {
            uint16_t sig=bf(1.f/(1.f+expf(-fp(g[qid*512+256+ch]))));
            ob=bf(fp(sig)*fp(ob));
            acc[j]=fp(ob);
        }
        a.out[qid*256+ch]=ob;
    }
    if constexpr (Gate) {
        if constexpr (Gate==3) r4d_fwht_part<8,16>(acc,lane);
        float hi=0;
        for(float v:acc) hi=fmaxf(hi,fabsf(v));
        for(int d=8;d;d/=2) hi=fmaxf(hi,__shfl_xor(hi,d,32));
        float sc=hi>0 ? hi*(1.f/q8_top<Gate==3>()) : 1.f;
        if(lane%16==0) scales[qid*2+lane/16]=sc;
        for(int j=0;j<8;j+=4)
            ((uint32_t*)codes)[qid*64+lane*2+j/4]=q8_pack4<Gate==3>(
                    acc[j],acc[j+1],acc[j+2],acc[j+3],1.f/sc);
    }
}

bool geometry(const RadTensor &pool,const RadTensor &live,int n) {
    return n>0 && n<=2048 && pool.dtype==RAD_U8 && pool.rank==4 && pool.shape[1]==1 &&
           pool.shape[2]==4 && (pool.shape[3]==261 || pool.shape[3]==214 || pool.shape[3]==278) &&
           pool.stride[0]==pool.shape[3]*4 && live.dtype==RAD_BF16 &&
           live.rank==2 && live.shape[1]==512 && live.stride[1]==1 &&
           (live.shape[0]==4992 || live.shape[0]==6528) && live.stride[0]==512;
}
} // namespace

extern "C" int seal_store(const RadArgs *a, RadStream stream) {
    if(!a || !a->t || a->n_t!=7) return RAD_E_INVAL;
    auto t=a->t;
    int n=int(t[0].shape[0]);
    if(t[2].dtype!=RAD_I32 || t[3].dtype!=RAD_I32 || t[4].dtype!=RAD_I32 ||
       t[2].stride[0]!=1 || t[3].stride[0]!=1 || t[4].stride[0]!=1 ||
       t[2].shape[0]<n || t[3].shape[0]<n || t[1].shape[0]<n ||
       !geometry(t[5],t[6],n) || t[0].stride[0]!=256 || t[1].stride[0]!=256 ||
       t[0].dtype!=RAD_BF16 || t[1].dtype!=RAD_BF16) return RAD_E_INVAL;
    Cache c{(uint8_t*)t[5].data,(uint16_t*)t[6].data,(int*)t[2].data,(int*)t[4].data,
            n,int(t[5].shape[3]),int(t[5].shape[0]),int(t[6].shape[0]/2)-2240,
            std::getenv("RADIANCE_SEAL_MEAN_PLANE")==nullptr};
    auto s=(hipStream_t)stream;
    hipLaunchKernelGGL(append_live,dim3(n),dim3(64),0,s,c,(uint16_t*)t[0].data,
                       (uint16_t*)t[1].data,(int*)t[3].data);
    hipLaunchKernelGGL(close_groups,dim3((n+15)/16,2),dim3(512),0,s,c);
    return hipGetLastError()==hipSuccess?RAD_OK:RAD_E_DEVICE;
}

extern "C" int seal_attend_slow(const RadArgs *a, RadStream stream) {
    if(!a || !a->t || (a->n_t!=8 && a->n_t!=11)) return RAD_E_INVAL;
    auto t=a->t;
    const int n=int(t[0].shape[0]), splits=n<=32 ? 32 : n<=256 ? 8 : 2;
    if(!geometry(t[1],t[6],n) || t[0].stride[0]!=2048 || t[7].stride[0]!=2048 ||
       t[0].dtype!=RAD_BF16 || t[7].dtype!=RAD_BF16 || t[2].stride[0]!=513 ||
       !a->scratch || a->scratch_bytes<int64_t(n)*8*splits*pitch*4) return RAD_E_INVAL;
    Cache c{(uint8_t*)t[1].data,(uint16_t*)t[6].data,(int*)t[4].data,(int*)t[5].data,
            n,int(t[1].shape[3]),int(t[1].shape[0]),int(t[6].shape[0]/2)-2240,
            std::getenv("RADIANCE_SEAL_MEAN_PLANE")==nullptr};
    Attention arg{c,(uint16_t*)t[0].data,(int*)t[2].data,(int*)t[3].data,513,splits,
                  (float*)a->scratch,(uint16_t*)t[7].data};
    const dim3 grid(splits,n*8);
    auto s=(hipStream_t)stream;
    if(c.row_bytes==261)
        hipLaunchKernelGGL((attend_pages<4,false>),grid,dim3(128),0,s,arg);
    else if(c.row_bytes==214)
        hipLaunchKernelGGL((attend_pages<2>),grid,dim3(128),0,s,arg);
    else
        hipLaunchKernelGGL((attend_pages<4>),grid,dim3(128),0,s,arg);
    if(a->n_t==8) {
        hipLaunchKernelGGL((finish<0>),dim3(n*8),dim3(32),0,s,arg,nullptr,nullptr,nullptr);
    } else {
        if(t[8].stride[0]!=4096 || t[8].dtype!=RAD_BF16 || t[9].stride[0]!=2048 ||
           t[10].stride[0]!=16 || t[10].dtype!=RAD_F32) return RAD_E_INVAL;
        auto gate=(uint16_t*)t[8].data;
        auto codes=(uint8_t*)t[9].data;
        auto scales=(float*)t[10].data;
        if(t[9].dtype==RAD_I8)
            hipLaunchKernelGGL((finish<3>),dim3(n*8),dim3(32),0,s,arg,gate,codes,scales);
        else if(t[9].dtype==RAD_F8E4M3)
            hipLaunchKernelGGL((finish<1>),dim3(n*8),dim3(32),0,s,arg,gate,codes,scales);
        else return RAD_E_DTYPE;
    }
    return hipGetLastError()==hipSuccess?RAD_OK:RAD_E_DEVICE;
}
