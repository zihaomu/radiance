// Exhaustive tail-biting CPTC oracle for experiments. L=10, T=128.
// Score all starting states in SIMD, then backtrack only the winning cut.
// Build without FP contraction or fast-math to match trellis_ref.quantize.
#include <cmath>
#include <cstdint>
#include <algorithm>

template<int K>
static void solve(const float *x, const float *book, uint8_t *sym) {
    constexpr int P = 1 << K, S = 1024 / P;
    alignas(64) float a[S][S], b[S][S], cost[1024];
    auto *prev = a, *next = b;
    for (int r=0;r<S;r++)
        for (int s=0;s<S;s++) a[r][s] = r == s ? 0 : INFINITY;
    for (int d=127;d>=0;--d) {
        for (int t=0;t<1024;t++) { float z=x[d]-book[t]; cost[t]=z*z; }
        for (int n=0;n<S;n++) {
            // n = ((r << K) | symbol) & (S-1), t is the full 10-bit state.
            const int r=n>>K;
            for (int s=0;s<S;s++) next[n][s]=prev[r][s]+cost[n];
            for (int t=n+S;t<1024;t+=S) {
                #pragma omp simd
                for (int s=0;s<S;s++) next[n][s]=std::min(next[n][s],prev[t>>K][s]+cost[t]);
            }
        }
        std::swap(prev,next);
    }
    int cut=0;
    for(int s=1;s<S;s++) if(prev[s][s]<prev[cut][cut]) cut=s;
    uint8_t back[128][S];
    for(int r=0;r<S;r++) prev[0][r]=r==cut ? 0 : INFINITY;
    for(int d=127;d>=0;--d) {
        for(int n=0;n<S;n++) {
            float best=INFINITY;
            for(int t=n;t<1024;t+=S) {
                float z=x[d]-book[t], score=prev[0][t>>K]+z*z;
                if(score<best) { best=score; back[d][n]=uint8_t(t>>K); }
            }
            next[0][n]=best;
        }
        std::swap(prev,next);
    }
    int r=cut;
    for(int d=0;d<128;d++) {
        sym[d]=uint8_t(r&(P-1));
        r=back[d][r];
    }
}

extern "C" void cptc(const float *x, int n, int k, const float *book, uint8_t *symbols) {
    #pragma omp parallel for schedule(static) if(n>4)
    for(int i=0;i<n;i++) {
        if(k==2) solve<2>(x+i*128,book,symbols+i*128);
        else solve<4>(x+i*128,book,symbols+i*128);
    }
}
