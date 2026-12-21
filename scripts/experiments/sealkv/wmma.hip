// Experimental QSA dispatch. Forward the stock page geometry and split-KV epilogue
// without changing RadArgs, R4DArgs, or any production kernel registration.
#include "rad_plugin.h"
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include <algorithm>
#include <cmath>
using std::max;
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

namespace {
// Mirrors the D256/GQA8/BS4 instantiation of r4d_attn_paged_gqa8.hip.
constexpr int options=3429947 | O_KVI4R;
static_assert((options & O_PF16) != 0);

R4DArgs qsa_args(const RadArgs& call) {
    const auto *t=call.t;
    R4DArgs r{};
    r.q=t[0].data;
    r.kv=t[1].data;
    r.block_table=(const int*)t[2].data;
    r.seqused_k=(const int*)t[3].data;
    r.out=t[7].data;
    r.scratch=call.scratch;
    r.num_seqs=r.total_q=int(t[0].shape[0]);
    r.q_len=1;
    r.q_heads=8;
    r.kv_heads=1;
    r.head_dim=256;
    r.block_size=4;
    r.max_blocks=513;
    r.max_ctx=2052;
    r.kv_block_stride=t[1].stride[0];
    r.kv_head_stride=t[1].stride[1];
    r.scale=.0625f;
    r.causal=1;
    r.i4r_rot=3;
    return r;
}

template<int GQ>
void merge(const R4DArgs& r,int sp,hipStream_t stream,const R4DGateQuant& gate) {
    const int jobs=r.num_seqs*8;
    if(jobs>=256 && sp<=64) {
        if constexpr (GQ)
            hipLaunchKernelGGL((r4d_attn_splitkv_combine_vec_gq_kernel<256,4,1,2,0,GQ,1>),
                               dim3(jobs/2),dim3(64),0,stream,r,sp,16,gate);
        else
            hipLaunchKernelGGL((r4d_attn_splitkv_combine_vec_kernel<256,4,1,2,0,0,1>),
                               dim3(jobs/2),dim3(64),0,stream,r,sp,16);
    } else {
        if constexpr (GQ)
            hipLaunchKernelGGL((r4d_attn_splitkv_combine_gq_kernel<256,4,1,0,GQ,1>),
                               dim3(jobs),dim3(256),sp*4,stream,r,sp,16,gate);
        else
            hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<256,4,1,0,0,1>),
                               dim3(jobs),dim3(256),sp*4,stream,r,sp,16);
    }
}

int finish_wmma(const RadArgs& call,const R4DArgs& r,int sp,hipStream_t s) {
    if(call.n_t==8) merge<0>(r,sp,s,{});
    else {
        const auto *t=call.t;
        const bool had=t[9].dtype==RAD_I8;
        R4DGateQuant gate{(const uint16_t*)t[8].data+256,(uint8_t*)t[9].data,
                          (float*)t[10].data,512,256,2,had,had};
        if(had) merge<3>(r,sp,s,gate);
        else merge<1>(r,sp,s,gate);
    }
    return hipGetLastError()==hipSuccess?RAD_OK:RAD_E_DEVICE;
}
} // namespace

// Test-only launch with *real* i4r bytes. No Seal layout is accepted.
extern "C" int seal_identity_i4r(const RadArgs* call,RadStream stream) {
    if(!call || !call->t || (call->n_t!=8 && call->n_t!=11) || !call->scratch ||
       call->t[1].stride[0]!=1040 || call->t[2].stride[0]!=513) return RAD_E_INVAL;
    auto r=qsa_args(*call);
    const int sp=r4d_decode_splits(&r,16);
    if(call->scratch_bytes<r4d_decode_scratch(&r,sp,options)) return RAD_E_SCRATCH;
    const auto s=(hipStream_t)stream;
    hipLaunchKernelGGL((r4d_attn_decode_kernel<1,16,256,8,4,0,options>),
                       dim3(sp,1,r.num_seqs),dim3(32),0,s,r,sp);
    return finish_wmma(*call,r,sp,s);
}

#include <cstring>
#include <cstdlib>

namespace sealwmma {
using D=DT16<1>;
using Frag=typename D::frag;
using Half2=_Float16 __attribute__((ext_vector_type(2)));

struct Pages {
    const int *positions, *map;
    const uint16_t *live;
    int pages,tail;
    bool striped;
};

__device__ __forceinline__ uint32_t signed_pairs(uint32_t w) {
    w=(w|(w<<8))&0x00ff00ffu;
    w=(w|(w<<4))&0x0f0f0f0fu;
    w=(w|(w<<2))&0x33333333u;
    return w|((w&0x22222222u)*6u);
}

// v1's residuals use mid-rise levels; means use signed integers biased by 8.
template<bool Mean>
__device__ __forceinline__ Frag expand(uint32_t word,uint32_t sc,uint32_t mu,uint32_t ms) {
    uint32_t w[4];
    i4x8_to_f16x4w_mr(word,sc*0x10001u,w);
    if constexpr (Mean) {
        const uint32_t ev=mu&0x0f0f0f0fu,od=(mu>>4)&0x0f0f0f0fu;
        const Half2 scale=__builtin_bit_cast(Half2,ms*0x10001u);
        #pragma unroll
        for(int j=0;j<4;j++) {
            uint32_t val=__builtin_amdgcn_perm(od,ev,0x0c040c00u+j*0x10001u)|0x64006400u;
            Half2 m=__builtin_bit_cast(Half2,val)-(_Float16)1032.f;
            w[j]=__builtin_bit_cast(uint32_t,__builtin_bit_cast(Half2,w[j])+m*scale);
        }
    }
    return D::mk(make_uint2(w[0],w[1]),make_uint2(w[2],w[3]));
}

// Pair low and high halves of each word. Two fp16 mantissas can
// then be filled by one shift and one mask/or, also for the 2-bit V
// levels. Permute Q once, and scatter V back during the LDS transpose.
__device__ __forceinline__ Frag interleave(Frag f) {
    return __builtin_shufflevector(f,f,0,4,1,5,2,6,3,7);
}
template<int Bits,bool Mean>
__device__ __forceinline__ Frag paired(uint32_t raw,uint32_t sc,uint32_t mu,uint32_t ms) {
    uint32_t w[4];
    uint32_t u=Bits==4 ? raw^0x88888888u : ((raw|(raw<<8))&0x00ff00ffu)^0x00aa00aau;
    const Half2 scale=__builtin_bit_cast(Half2,sc*0x10001u);
    const Half2 mu_scale=__builtin_bit_cast(Half2,ms*0x10001u);
    #pragma unroll
    for(int i=0;i<4;i++) {
        uint32_t x=(((u>>(i*Bits))&(Bits==4?0x000f000fu:0x00030003u))<<1)|0x60006000u;
        Half2 r=(__builtin_bit_cast(Half2,x)-(_Float16)(Bits==4?519.5f:513.5f))*scale;
        if constexpr (Mean) {
            uint32_t m=((mu>>(4*i))&0x000f000fu)|0x64006400u;
            r+=(__builtin_bit_cast(Half2,m)-(_Float16)1032.f)*mu_scale;
        }
        w[i]=__builtin_bit_cast(uint32_t,r);
    }
    return D::mk(make_uint2(w[0],w[1]),make_uint2(w[2],w[3]));
}

template<int Width,bool Fast>
struct Row {
    static constexpr bool mean=Width!=261;
    static constexpr int stride=Width==214?196:260;
    const uint8_t *data;
    const uint16_t *hot;
    const uint32_t *words[4];
    uint32_t ks,vs,scale;
    bool cold;

    __device__ __forceinline__ Row(const R4DArgs& a,Pages b,int physical,int offset,int len) {
        const int page_bytes=mean && !b.striped ? 4*stride+4 : 4*Width;
        auto page=[&](int id) { return (const uint8_t*)a.kv+size_t(id)*page_bytes; };
        const auto base=page(physical);
        const int logical=*(const int*)base, group=logical&~3;
        const int tok=logical*4+offset;
        cold=logical>=32 && group*4+16<=len-b.tail;
        data=base+(mean && b.striped?72:4)+offset*stride;
        const int slot=tok<128?tok:128+(tok-128)%(b.tail+2112);
        hot=b.live+(b.tail+2240+slot)*512;
        if(cold) {
            scale=*(const uint32_t*)(data+stride-4);
            if constexpr (mean) {
                auto rec=(const uint32_t*)(page(b.pages)+(group/4)*272);
                #pragma unroll
                for(int j=0;j<4;j++)
                    words[j]=b.striped?(const uint32_t*)(page(b.map[group+j])+8):rec+j*16;
                const uint32_t s=b.striped?words[0][-1]:rec[64];
                ks=__builtin_bit_cast(uint16_t,(__fp16)__uint_as_float(s<<16));
                vs=__builtin_bit_cast(uint16_t,(__fp16)__uint_as_float(s&0xffff0000u));
            }
        }
    }

    // Four lanes share one page. The lanes jointly unpack its 256 K and
    // 256 V mean channels instead of expanding both vectors four times.
    template<bool Separate>
    __device__ __forceinline__ void stage_means(Frag *stash,int c,int h,uint16_t *vm) const {
        #pragma unroll
        for(int j=0;j<8;j++) {
            const int t=4*j+c%4,o=2*t+h;
            Frag m={};
            if(cold) m=expand<true>(0,0,words[t/8][o%16],t<16?ks:vs);
            if constexpr (Separate) {
                if(j>=4) {
                    auto v=__builtin_bit_cast(v8s,m);
                    #pragma unroll
                    for(int i=0;i<8;i++) vm[(o-32)*8+i]=v[i];
                } else stash[o]=m;
            } else stash[o]=m;
        }
    }

    template<bool Value,bool Mixed,int Shared>
    __device__ __forceinline__ Frag get(int t,int h,const Frag *stash) const {
        const int o=2*t+h;
        if(Mixed && !cold) {
            const uint4 u=*(const uint4*)(hot+(Value?256:0)+o*8);
            Frag v=D::mk(make_uint2(u.x,u.y),make_uint2(u.z,u.w));
            return Fast?interleave(v):v;
        }
        uint32_t w;
        if constexpr (Value && Width==214) {
            w=((const uint16_t*)(data+128))[o];
            if constexpr (!Fast) w=signed_pairs(w);
        }
        else w=((const uint32_t*)(data+(Value?128:0)))[o];
        uint32_t mu=0,ms=0;
        if constexpr (mean && Shared==2) {
            return expand<false>(w,Value?scale>>16:scale&65535,0,0);
        } else if constexpr (mean && Shared) {
            auto x=expand<false>(w,Value?scale>>16:scale&65535,0,0);
            return x+stash[(Value?32:0)+o];
        } else if constexpr (mean) {
            mu=words[(Value?2:0)+t/8][o%16];
            ms=Value?vs:ks;
        }
        if constexpr (Fast)
            return paired<Value && Width==214 ? 2:4,mean>(w,Value?scale>>16:scale&65535,mu,ms);
        return expand<mean>(w,Value?scale>>16:scale&65535,mu,ms);
    }
};

// D256 GQA8, one wave owns all eight heads and one split of the selected
// pages. This matches the i4r PF16 partial/split ABI, including inactive splits.
template<int Width,int Shared,int FixedTail=0>
__global__ __launch_bounds__(32) void selected_wmma(R4DArgs a,Pages b,int splits) {
    constexpr bool fast=FixedTail!=0;
    if constexpr (fast) { b.striped=true; b.tail=FixedTail; }
    const int seq=blockIdx.z, sp=blockIdx.x, lane=threadIdx.x,c=lane&15,h=lane>>4;
    const int ctx=a.seqused_k[seq],ntl=(ctx+15)/16,tps=(ntl+splits-1)/splits;
    const int lo=sp*tps,hi=min(lo+tps,ntl);
    if(lo>=hi) return;
    const int len=b.positions[seq]+1;
    auto bt=a.block_table+seq*513;
    auto qp=(const uint16_t*)a.q+(seq*8+(c%8))*256;
    uint32_t qw[16][4];
    r4d_i4r::rot256_frag_pk(qp,lane,.0625f*1.44269504089f,qw);
    __shared__ Frag qs[16][32];
    #pragma unroll
    for(int t=0;t<16;t++) {
        Frag q=D::mk(make_uint2(qw[t][0],qw[t][1]),make_uint2(qw[t][2],qw[t][3]));
        qs[t][lane]=fast?interleave(q):q;
    }
    lds_barrier();
    v8f acc[16]={};
    float l_i=0,m_ref=-3.e38f;
    __shared__ __align__(16) uint16_t vt[256*24];
    __shared__ Frag stash[Shared?4:1][Shared==2?32:64];
    __shared__ uint16_t vm[Shared==2?4:1][256];
    #pragma unroll 1
    for(int tile=lo;tile<hi;tile++) {
        const int k0=tile*16,kk=min(k0+c,ctx-1);
        Row<Width,fast> row(a,b,bt[kk/4],kk%4,len);
        auto part=stash[Shared?c/4:0];
        if constexpr (Shared) {
            row.template stage_means<Shared==2>(part,c,h,vm[Shared==2?c/4:0]);
            lds_barrier();
        }
        auto stage=[&](auto mix) {
            constexpr bool mixed=decltype(mix)::value;
            #pragma unroll
            for(int t=0;t<16;t++) {
                auto v=__builtin_bit_cast(v8s,row.template get<true,mixed,Shared>(t,h,part));
                #pragma unroll
                for(int j=0;j<8;j++) vt[(16*t+h*8+(fast?j/2+4*(j%2):j))*24+c]=v[j];
            }
            v8f result={};
            #pragma unroll
            for(int t=0;t<16;t+=4) {
                Frag keys[4];
                #pragma unroll
                for(int j=0;j<4;j++) keys[j]=row.template get<false,mixed,Shared>(t+j,h,part);
                sched_barrier();
                #pragma unroll
                for(int j=0;j<4;j++) result=D::wmma(keys[j],qs[t+j][lane],result);
            }
            return result;
        };
        v8f s=wave_any(!row.cold)?stage(std::true_type{}):stage(std::false_type{});
        if constexpr (Shared==2) {
            // Only two distinct means per half of a 16-key tile. Each result
            // broadcasts to the four visible residual scores of its page.
            v8f correction={};
            #pragma unroll
            for(int t=0;t<16;t++)
                correction=D::wmma(stash[(c>>3)*2+(c&1)][t*2+h],qs[t][lane],correction);
            #pragma unroll
            for(int e=0;e<8;e++) s[e]+=correction[e/4];
        }
        float sc[8],smax=-INFINITY;
        #pragma unroll
        for(int e=0;e<8;e++) {
            sc[e]=k0+8*h+e<ctx?s[e]:-INFINITY;
            smax=fmaxf(smax,sc[e]);
        }
        if(wave_any(smax>m_ref+D::GROW)) {
            const float next=fmaxf(fmaxf(smax,swap16(smax)),m_ref);
            const float alpha=ex2(m_ref-next);
            #pragma unroll
            for(int t=0;t<16;t++) acc[t]*=alpha;
            l_i*=alpha;
            m_ref=next;
        }
        uint32_t pw[4];
        float sum=0,mass[2]={};
        #pragma unroll
        for(int e=0;e<8;e+=2) {
            float p0=ex2(sc[e]-m_ref),p1=ex2(sc[e+1]-m_ref);
            pw[e/2]=D::pk(p0,p1);
            sum+=p0; sum+=p1;
            if constexpr (Shared==2) mass[e/4]+=p0+p1;
        }
        l_i+=sum;
        auto prob=D::mk(make_uint2(pw[0],pw[1]),make_uint2(pw[2],pw[3]));
        lds_barrier();
        #pragma unroll
        for(int t=0;t<16;t++) {
            const auto u=*(const uint4*)(vt+(16*t+c)*24+h*8);
            auto value=D::mk(make_uint2(u.x,u.y),make_uint2(u.z,u.w));
            acc[t]=D::wmma(value,prob,acc[t]);
        }
        if constexpr (Shared==2) {
            auto weights=D::mk(make_uint2(D::pk(mass[0],mass[1]),0),make_uint2(0,0));
            #pragma unroll
            for(int t=0;t<16;t++) {
                unsigned packed=vm[2*h][t*16+c]|(uint32_t(vm[2*h+1][t*16+c])<<16);
                auto value=D::mk(make_uint2(packed,0),make_uint2(0,0));
                acc[t]=D::wmma(value,weights,acc[t]);
            }
        }
        lds_barrier();
    }
    if(c>=8) return;
    const float lrow=l_i+swap16_fi(l_i);
    const int idx=(seq*8+c)*splits+sp;
    const int nrow=a.num_seqs*8*splits;
    auto op=(uint16_t*)a.scratch+idx*256;
    auto sm=(float*)((uint16_t*)a.scratch+nrow*256);
    const float inv=lrow>0 ? 1.f/lrow : 0.f;
    #pragma unroll
    for(int t=0;t<16;t++) {
        uint32_t tw[4];
        #pragma unroll
        for(int j=0;j<8;j+=2) tw[j/2]=D::pk(acc[t][j]*inv,acc[t][j+1]*inv);
        *(uint4*)(op+t*16+h*8)=make_uint4(tw[0],tw[1],tw[2],tw[3]);
    }
    if(!h) { sm[idx]=m_ref; sm[nrow+idx]=lrow; }
}
// Optional locality experiment. Sort only full pages within a wave. Leave a
// ragged last page in its original slot so the usual causal mask still applies.
__global__ void group_pages(R4DArgs a,int bytes,int *out) {
    const int seq=blockIdx.y,lane=threadIdx.x;
    const int i=blockIdx.x*32+lane,full=a.seqused_k[seq]/4;
    const int offset=seq*513+i;
    int page=i<full ? a.block_table[offset] : 0;
    int key=i<full ? *(const int*)((const uint8_t*)a.kv+size_t(page)*bytes) : 0x7fffffff;
    #pragma unroll
    for(int size=2;size<=32;size*=2) {
        #pragma unroll
        for(int stride=size/2;stride;stride/=2) {
            int peer=__shfl_xor(key,stride,32);
            int other=__shfl_xor(page,stride,32);
            bool ascending=((lane&size)!=0)==((lane&stride)!=0);
            if(ascending ? peer<key : peer>key) { key=peer; page=other; }
        }
    }
    if(i<full) out[offset]=page;
    if(!i && (a.seqused_k[seq]&3)) out[offset+full]=a.block_table[offset+full];
}
} // namespace sealwmma

extern "C" int seal_attend(const RadArgs* call, RadStream stream) {
    if(!call || !call->t || (call->n_t!=8 && call->n_t!=11)) return RAD_E_INVAL;
    auto t=call->t;
    int n=int(t[0].shape[0]),width=int(t[1].shape[3]);
    for(int i=0;i<call->n_t;i++) if(!t[i].data) return RAD_E_INVAL;
    for(int i=2;i<=5;i++) if(t[i].dtype!=RAD_I32) return RAD_E_DTYPE;
    if(t[2].shape[0]<n || t[3].shape[0]<n || t[4].shape[0]<n ||
       t[3].stride[0]!=1 || t[4].stride[0]!=1 || t[5].stride[0]!=1 ||
       t[6].rank!=2 || t[6].shape[1]!=512 || t[6].stride[1]!=1 ||
       t[7].shape[0]<n) return RAD_E_INVAL;
    if(n<1 || n>2048 || t[1].dtype!=RAD_U8 || t[1].rank!=4 ||
       t[1].shape[1]!=1 || t[1].shape[2]!=4 || t[1].stride[0]!=width*4 ||
       t[0].stride[0]!=2048 || t[7].stride[0]!=2048 || t[0].dtype!=RAD_BF16 ||
       t[7].dtype!=RAD_BF16 || t[2].stride[0]!=513 || (t[6].shape[0]!=4992 && t[6].shape[0]!=6528) ||
       t[6].stride[0]!=512 || t[6].dtype!=RAD_BF16) return RAD_E_INVAL;
    if(call->n_t==11 && (t[8].stride[0]!=4096 || t[8].dtype!=RAD_BF16 ||
       t[9].stride[0]!=2048 || (t[9].dtype!=RAD_I8 && t[9].dtype!=RAD_F8E4M3) ||
       t[10].stride[0]!=16 || t[10].dtype!=RAD_F32)) return RAD_E_INVAL;
    const char *tag=std::getenv("RADIANCE_SEAL_READER");
    if(tag && std::strcmp(tag,"wmma")) return RAD_E_INVAL;
    auto r=qsa_args(*call);
    int sp=r4d_decode_splits(&r,16);
    if(auto env=std::getenv("RADIANCE_SEAL_SPLITS")) {
        char *end=nullptr;
        long override_sp=std::strtol(env,&end,10);
        if(*end || override_sp<1 || override_sp>64 || n*override_sp>4096) return RAD_E_INVAL;
        sp=int(override_sp);
    }
    if(!call->scratch || call->scratch_bytes<r4d_decode_scratch(&r,sp,options)) return RAD_E_SCRATCH;
    auto s=(hipStream_t)stream;
    sealwmma::Pages b{(const int*)t[4].data,(const int*)t[5].data,(const uint16_t*)t[6].data,
                      int(t[1].shape[0]),int(t[6].shape[0]/2)-2240,
                      std::getenv("RADIANCE_SEAL_MEAN_PLANE")==nullptr};
    bool shared=std::getenv("RADIANCE_SEAL_LDS_MEAN");
    bool split=std::getenv("RADIANCE_SEAL_MEAN_SPLIT");
    bool pair=std::getenv("RADIANCE_SEAL_PAIR");
    if((shared && split) || (pair && (shared || split || !b.striped))) return RAD_E_INVAL;
    if(std::getenv("RADIANCE_SEAL_GROUP_PAGES")) {
        long used=r4d_decode_scratch(&r,sp,options);
        if(call->scratch_bytes<used+int64_t(n)*513*4) return RAD_E_SCRATCH;
        auto sorted=(int*)((uint8_t*)call->scratch+used);
        int bytes=4*width-(b.striped || width==261 ? 0:68);
        hipLaunchKernelGGL(sealwmma::group_pages,dim3(16,n),dim3(32),0,s,r,bytes,sorted);
        r.block_table=sorted;
    }
    auto run=[&](auto W) {
        constexpr int w=decltype(W)::value;
        if constexpr(w!=261) {
            if(split) {
                hipLaunchKernelGGL((sealwmma::selected_wmma<w,2>),dim3(sp,1,n),dim3(32),0,s,r,b,sp);
                return;
            }
            if(shared) {
                hipLaunchKernelGGL((sealwmma::selected_wmma<w,true>),dim3(sp,1,n),dim3(32),0,s,r,b,sp);
                return;
            }
        }
        if(pair) {
            if(b.tail==256)
                hipLaunchKernelGGL((sealwmma::selected_wmma<w,0,256>),dim3(sp,1,n),dim3(32),0,s,r,b,sp);
            else
                hipLaunchKernelGGL((sealwmma::selected_wmma<w,0,1024>),dim3(sp,1,n),dim3(32),0,s,r,b,sp);
            return;
        }
        hipLaunchKernelGGL((sealwmma::selected_wmma<w,false>),dim3(sp,1,n),dim3(32),0,s,r,b,sp);
    };
    if(width==261) run(std::integral_constant<int,261>{});
    else if(width==278) run(std::integral_constant<int,278>{});
    else if(width==214) run(std::integral_constant<int,214>{});
    else return RAD_E_INVAL;
    return finish_wmma(*call,r,sp,s);
}
