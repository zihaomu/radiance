// CPU oracle for D=256. K4 and V4 always call the production Radiance codec.
#include "rad_kv_i4r.h"
#include <cmath>
#include <cstdint>

static uint16_t encode2(const float *y, uint8_t *codes) {
    float am = 0.0f, best_e = 0.0f;
    uint16_t chosen = 0;
    for (int i = 0; i < 256; ++i) am = fmaxf(am, fabsf(y[i]));
    for (int j = 0; j < 16; ++j) {
        // From 0.25 to 1 of the absolute maximum, divided by 1.5.
        const uint16_t sh = rad_f32_to_f16(fminf(am * ((5+j)/30.f), 32768.f));
        const float s = rad_f16_to_f32(sh), inv = s ? 1.f/s : 0;
        float err[32] = {};
        for (int l = 0; l < 32; ++l) {
            for (int k = 0; k < 8; ++k) {
                float v = y[8*l+k];
                int c = rad_kvr_code_of(v,s,inv,2);
                float d = fmaf(float(c)+0.5f,s,-v);
                err[l] = fmaf(d,d,err[l]);
            }
        }
        for (int stride=1; stride<32; stride*=2)
            for (int i=0; i<32; i+=2*stride) err[i]+=err[i+stride];
        if (!j || err[0] < best_e) { chosen=sh; best_e=err[0]; }
    }
    const float s=rad_f16_to_f32(chosen), inv=s ? 1.f/s : 0;
    for (int i=0;i<64;++i) {
        unsigned b=0;
        for (int j=0;j<4;++j) b |= (unsigned(rad_kvr_code_of(y[4*i+j],s,inv,2)) & 3u) << (2*j);
        codes[i]=(uint8_t)b;
    }
    return chosen;
}

extern "C" void encode_rows(const float *x, int n, int bits, uint8_t *packed, uint16_t *scales) {
    #pragma omp parallel for if(n>=128)
    for(int i=0;i<n;++i) {
        uint8_t *row=packed+i*32*bits;
        scales[i]=bits==2 ? encode2(x+256*i,row) : rad_kvr_quant(x+256*i,256,4,row,nullptr);
    }
}

extern "C" void stock_i4r(const float *x, int n, uint8_t *dst) {
    for(int i=0;i<n;++i)
        for(int h=0;h<2;++h)
            rad_kvr_put_rot(dst+260*i,256,4,h,x+(2*i+h)*256,1);
}
