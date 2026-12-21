#pragma once
#include "r4d_kv_i4r.h"

namespace sealcodec {
__device__ float fp(uint16_t u) { return __uint_as_float(uint32_t(u)<<16); }
__device__ uint16_t bf(float x) {
    uint32_t u=__float_as_uint(x);
    return uint16_t((u+0x7fff+((u>>16)&1))>>16);
}
__device__ uint16_t quant2(float (&v)[8], uint32_t &w) {
    float hi=0, best=0;
    for (float x:v) hi=fmaxf(hi,fabsf(x));
    hi=r4d_wave_max(hi);
    __fp16 scale=0;
    #pragma unroll 1
    for(int j=0;j<16;j++) {
        __fp16 h=(__fp16)fminf(hi*((5+j)/30.f),32768.f);
        float s=float(h), inv=s>0 ? 1.f/s : 0, e=0;
        for(float x:v) {
            float code=fminf(1.f,fmaxf(-2.f,floorf(x*inv)));
            float diff=fmaf(code+0.5f,s,-x);
            e=fmaf(diff,diff,e);
        }
        e+=r4d_xor_lane<1>(e);
        e+=r4d_xor_lane<2>(e);
        e+=r4d_xor_lane<4>(e);
        e+=r4d_xor_lane<8>(e);
        e+=r4d_xor_lane<16>(e);
        if(!j || e<best) { scale=h; best=e; }
    }
    float inv=scale>0 ? 1.f/float(scale) : 0;
    w=0;
    for(int j=0;j<8;j++) {
        int code=int(fminf(1.f,fmaxf(-2.f,floorf(v[j]*inv))));
        w|=(unsigned(code)&3u)<<(j*2);
    }
    return __builtin_bit_cast(uint16_t,scale);
}

// One wave per row, one CTA per K/V half of a complete group.
__device__ void encode_group(float (&x)[8], float sums[16][256], int group_size,
                             int role, int stride, uint8_t *dst, uint32_t *mean_word,
                             uint16_t *mean_scale) {
    int row=threadIdx.x/32,lane=threadIdx.x%32,col=lane*8;
    r4d_i4r::flip<8>(x,r4d_i4r::sign_bits(col,8));
    r4d_fwht_wave<256>(x,lane);
    for(int j=0;j<8;j++) x[j]*=0.0625f;
    if(mean_word) {
        for(int j=0;j<8;j++) sums[row][col+j]=x[j];
        __syncthreads();
        for(int step=1;step<group_size;step*=2) {
            if(!(row%(step*2))) {
                for(int j=0;j<8;j++) sums[row][col+j]+=sums[row+step][col+j];
            }
            __syncthreads();
        }
        float am=0;
        for(int j=0;j<8;j++) am=fmaxf(am,fabsf(sums[0][col+j]));
        float scale=fp(bf((r4d_wave_max(am)/group_size)/7.f));
        uint32_t word=0;
        for(int j=0;j<8;j++) {
            int c=int(rintf((sums[0][col+j]/group_size)/fmaxf(scale,1e-30f)));
            c=max(-8,min(7,c));
            word|=unsigned(c+8)<<(4*j);
            x[j]-=float(c)*scale;
        }
        if(!row) {
            *mean_word=word;
            if(!lane) *mean_scale=bf(scale);
        }
    }
    uint32_t w=0;
    uint16_t scale;
    if(role && stride==196) {
        scale=quant2(x,w);
        ((uint16_t*)(dst+128))[lane]=uint16_t(w);
    } else {
        scale=r4d_i4r::quant<256>(x,lane,1.f,0,&w);
        ((uint32_t*)dst)[role*32+lane]=w;
    }
    if(!lane) ((uint16_t*)(dst+stride-4))[role]=scale;
}

} // namespace sealcodec
