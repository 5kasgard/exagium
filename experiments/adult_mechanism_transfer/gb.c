
#include <stdint.h>
#include <math.h>
#include <string.h>
#define NB 64
/* Boosted oblivious trees. B: F x n bins (uint8). Trains on rows with fold != hold (hold < 0: all rows). s: scores of all rows.
   Splits (feature position, bin) and leaves are written per tree. If acc/ll are given, adds the held-out result after each tree. */
int train(const uint8_t *B, const uint8_t *y, const uint8_t *fold, int hold, int n, const int32_t *feat, int nf, int T, int D,
          double lr, double lam, double *s, int32_t *sf, int32_t *sb, double *leaf, double *acc, double *ll) {
    static double g[26048], h[26048], G[16*NB], H[16*NB]; static uint8_t L[26048];
    if (n<1 || n>26048 || D<1 || D>4 || nf<1 || T<1) return -1;
    double pos=0, m=0; for (int i=0;i<n;i++) if ((int)fold[i]!=hold) { pos+=y[i]; m++; }
    double bias=log(pos/(m-pos)); for (int i=0;i<n;i++) s[i]=bias;
    for (int t=0;t<T;t++) {
        for (int i=0;i<n;i++) { double p=1/(1+exp(-s[i])); g[i]=p-y[i]; h[i]=p*(1-p); }
        memset(L,0,n);
        for (int d=0;d<D;d++) {
            int nl=1<<d, bj=-1, bb=0; double best=-1;
            for (int j=0;j<nf;j++) {
                const uint8_t *b=B+(long)feat[j]*n; memset(G,0,sizeof(double)*nl*NB); memset(H,0,sizeof(double)*nl*NB);
                for (int i=0;i<n;i++) if ((int)fold[i]!=hold) { int k=L[i]*NB+b[i]; G[k]+=g[i]; H[k]+=h[i]; }
                double tg[16],th[16],lg[16],lh[16];
                for (int l=0;l<nl;l++) { tg[l]=th[l]=lg[l]=lh[l]=0; for (int c=0;c<NB;c++) { tg[l]+=G[l*NB+c]; th[l]+=H[l*NB+c]; } }
                for (int c=0;c<NB-1;c++) { double q=0;
                    for (int l=0;l<nl;l++) { lg[l]+=G[l*NB+c]; lh[l]+=H[l*NB+c]; double rg=tg[l]-lg[l], rh=th[l]-lh[l]; q+=lg[l]*lg[l]/(lh[l]+lam)+rg*rg/(rh+lam); }
                    if (q>best+1e-9) { best=q; bj=j; bb=c; } }
            }
            const uint8_t *b=B+(long)feat[bj]*n; for (int i=0;i<n;i++) L[i]|=(uint8_t)((b[i]>bb)<<d);
            sf[t*D+d]=bj; sb[t*D+d]=bb;
        }
        double lg[16]={0}, lh[16]={0}; for (int i=0;i<n;i++) if ((int)fold[i]!=hold) { lg[L[i]]+=g[i]; lh[L[i]]+=h[i]; }
        for (int l=0;l<(1<<D);l++) leaf[t*16+l]=-lr*lg[l]/(lh[l]+lam);
        for (int i=0;i<n;i++) s[i]+=leaf[t*16+L[i]];
        if (acc) for (int i=0;i<n;i++) if ((int)fold[i]==hold) { acc[t]+=((s[i]>0)==y[i]); double z=y[i]?s[i]:-s[i]; ll[t]+=z>-30?log1p(exp(-z)):-z; }
    }
    return 0;
}
