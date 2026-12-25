
#include <emmintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define NB 64
static inline __m128i op(int o, __m128i a, __m128i b) {
    switch (o) {
    case 0: return _mm_add_epi8(a, b);   case 1: return _mm_adds_epi8(a, b);  case 2: return _mm_adds_epu8(a, b);
    case 3: return _mm_sub_epi8(a, b);   case 4: return _mm_subs_epi8(a, b);  case 5: return _mm_subs_epu8(a, b);
    case 6: return _mm_avg_epu8(a, b);   case 7: return _mm_max_epu8(a, b);   case 8: return _mm_min_epu8(a, b);
    case 9: return _mm_cmpeq_epi8(a, b); case 10: return _mm_cmpgt_epi8(a, b); case 11: return _mm_and_si128(a, b);
    case 12: return _mm_andnot_si128(a, b); case 13: return _mm_or_si128(a, b); default: return _mm_xor_si128(a, b); }
}
/* p: loads, lag[3], steps, then (op, a, b) a step; values are numbered loads first, then steps; 1000 + c is the constant byte c.
   mx, sm: n x 4, the maximum and the sum of the recipe's bytes in each 16-byte block. Returns the number of blocks. */
int run(const uint8_t *X, int n, const int32_t *p, int32_t *mx, int32_t *sm) {
    int nl = p[0], ns = p[4], K = 0, off[4], nb = 0; const int32_t *st = p + 5;
    for (int k = 0; k < nl; k++) if (p[1 + k] > K) K = p[1 + k];
    int m = 64 - K; for (int o = 0; o + 16 <= m; o += 16) off[nb++] = o; if (m % 16) off[nb++] = m - 16;
    const __m128i z = _mm_setzero_si128();
    for (int i = 0; i < n; i++) for (int b = 0; b < nb; b++) {
        __m128i v[12]; const uint8_t *x = X + 64L * i + off[b];
        for (int k = 0; k < nl; k++) v[k] = _mm_loadu_si128((const __m128i *)(x + p[1 + k]));
        for (int s = 0; s < ns; s++) { int a = st[3*s+1], c = st[3*s+2];
            v[nl + s] = op(st[3*s], a >= 1000 ? _mm_set1_epi8((char)(a - 1000)) : v[a], c >= 1000 ? _mm_set1_epi8((char)(c - 1000)) : v[c]); }
        __m128i r = ns ? v[nl + ns - 1] : v[0], q = _mm_sad_epu8(r, z);
        sm[4*i+b] = _mm_cvtsi128_si32(q) + _mm_extract_epi16(q, 4);
        r = _mm_max_epu8(r, _mm_srli_si128(r, 8)); r = _mm_max_epu8(r, _mm_srli_si128(r, 4)); r = _mm_max_epu8(r, _mm_srli_si128(r, 2)); r = _mm_max_epu8(r, _mm_srli_si128(r, 1));
        mx[4*i+b] = _mm_cvtsi128_si32(r) & 255; }
    return nb;
}
/* bins as numpy: edges = unique(quantile(v, k/64, method="lower")), bin = searchsorted(edges, v, "left"). Values 0..16320. */
int binit(const int32_t *v, int n, uint8_t *out, int32_t *edges) {
    static __thread int cnt[16400]; static __thread uint8_t lut[16400]; int top = 0, ne = 0;
    for (int i = 0; i < n; i++) if (v[i] > top) top = v[i];
    memset(cnt, 0, sizeof(int) * (top + 2)); for (int i = 0; i < n; i++) cnt[v[i]]++;
    long cum = 0; int k = 1;
    for (int x = 0; x <= top; x++) { cum += cnt[x]; int hit = 0; while (k < 64 && (long)k * (n - 1) / 64 < cum) { hit = 1; k++; } lut[x] = (uint8_t)ne; if (hit) edges[ne++] = x; }
    for (int i = 0; i < n; i++) out[i] = lut[v[i]];
    return ne;
}
/* Boosted oblivious trees, as gb.c, but each level counts only the smaller child of a leaf and subtracts it from the parent. */
int train(const uint8_t *B, const uint8_t *y, const uint8_t *fold, int hold, int n, const int32_t *feat, int nf, int T, int D,
          double lr, double lam, double *s, int32_t *sf, int32_t *sb, double *leaf, double *acc, double *ll) {
    int m = 0, u = 0; int *tr = malloc(4L*n), *te = malloc(4L*n);
    for (int i = 0; i < n; i++) if ((int)fold[i] != hold) tr[m++] = i; else te[u++] = i;
    uint8_t *C = malloc((long)nf*m + 1), *E = malloc((long)nf*u + 1);
    for (int j = 0; j < nf; j++) { const uint8_t *b = B + (long)feat[j]*n; for (int i = 0; i < m; i++) C[(long)j*m+i] = b[tr[i]]; for (int i = 0; i < u; i++) E[(long)j*u+i] = b[te[i]]; }
    double *z = malloc(8L*m), *yy = malloc(8L*m), *gh = malloc(16L*m + 16), *H = aligned_alloc(64, (size_t)16*NB*2*8*nf + 64); int *ord = malloc(4L*m), *tmp = malloc(4L*m); uint8_t *L = malloc(m);
    double pos = 0; for (int i = 0; i < m; i++) { yy[i] = y[tr[i]]; pos += yy[i]; }
    double bias = log(pos/(m-pos)), *zt = malloc(8L*(u+1)); for (int i = 0; i < m; i++) z[i] = bias; for (int i = 0; i < u; i++) zt[i] = bias;
    const long W = NB*2;
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < m; i++) { double p = 1/(1+exp(-z[i])); gh[2*i] = p-yy[i]; gh[2*i+1] = p*(1-p); }
        int st[17]; st[0] = 0; st[1] = m; for (int i = 0; i < m; i++) ord[i] = i; memset(L, 0, m);
        for (int d = 0; d < D; d++) {
            int nl = 1<<d, bj = -1, bb = 0; double best = -1;
            for (int j = 0; j < nf; j++) {
                const uint8_t *b = C + (long)j*m; double *hj = H + (long)j*16*W;
                if (!d) { memset(hj, 0, 8*W); for (int i = 0; i < m; i++) { double *q = hj + 2*b[i]; _mm_storeu_pd(q, _mm_add_pd(_mm_loadu_pd(q), _mm_loadu_pd(gh+2*i))); } }
                else for (int l = 0; l < nl/2; l++) { int r = l + nl/2, a0 = st[l+1]-st[l], a1 = st[r+1]-st[r], sm = a0 <= a1 ? l : r, bg = a0 <= a1 ? r : l;
                    double hp[NB*2], *hs = hj + sm*W, *hb = hj + bg*W; memcpy(hp, hj + l*W, 8*W); memset(hs, 0, 8*W);
                    for (int q = st[sm]; q < st[sm+1]; q++) { int i = ord[q]; double *w = hs + 2*b[i]; _mm_storeu_pd(w, _mm_add_pd(_mm_loadu_pd(w), _mm_loadu_pd(gh+2*i))); }
                    for (int c = 0; c < W; c++) hb[c] = hp[c] - hs[c]; }
                double tg[8], th[8], lg[8], lh[8];
                for (int l = 0; l < nl; l++) { tg[l] = th[l] = lg[l] = lh[l] = 0; for (int c = 0; c < NB; c++) { tg[l] += hj[l*W+2*c]; th[l] += hj[l*W+2*c+1]; } }
                for (int c = 0; c < NB-1; c++) { double q = 0;
                    for (int l = 0; l < nl; l++) { lg[l] += hj[l*W+2*c]; lh[l] += hj[l*W+2*c+1]; double rg = tg[l]-lg[l], rh = th[l]-lh[l]; q += lg[l]*lg[l]/(lh[l]+lam)+rg*rg/(rh+lam); }
                    if (q > best+1e-9) { best = q; bj = j; bb = c; } }
            }
            const uint8_t *b = C + (long)bj*m; int ns[17], at = 0, ct[16] = {0};
            for (int i = 0; i < m; i++) { L[i] |= (uint8_t)((b[i] > bb) << d); ct[L[i]]++; }
            for (int l = 0; l < 2*nl; l++) { ns[l] = at; at += ct[l]; } ns[2*nl] = at; int f[16]; memcpy(f, ns, 4*2*nl);
            for (int i = 0; i < m; i++) tmp[f[L[i]]++] = i;
            memcpy(ord, tmp, 4L*m); memcpy(st, ns, 4*(2*nl+1));
            sf[t*D+d] = bj; sb[t*D+d] = bb;
        }
        double lg[16] = {0}, lh[16] = {0}; for (int i = 0; i < m; i++) { lg[L[i]] += gh[2*i]; lh[L[i]] += gh[2*i+1]; }
        for (int l = 0; l < (1<<D); l++) leaf[t*16+l] = -lr*lg[l]/(lh[l]+lam);
        for (int i = 0; i < m; i++) z[i] += leaf[t*16+L[i]];
        for (int i = 0; i < u; i++) { int l = 0; for (int d = 0; d < D; d++) l |= (E[(long)sf[t*D+d]*u+i] > sb[t*D+d]) << d; zt[i] += leaf[t*16+l];
            if (acc) { double w = y[te[i]] ? zt[i] : -zt[i]; acc[t] += ((zt[i] > 0) == y[te[i]]); ll[t] += w > -30 ? log1p(exp(-w)) : -w; } }
    }
    for (int i = 0; i < m; i++) s[tr[i]] = z[i]; for (int i = 0; i < u; i++) s[te[i]] = zt[i];
    free(tr); free(te); free(C); free(E); free(z); free(zt); free(yy); free(gh); free(H); free(ord); free(tmp); free(L); return 0;
}
/* best gain of one split on (g, h), for each of F features, two threads */
typedef struct { const uint8_t *B; long a, b; int n; const float *gh; double lam; float *out; } job;
static void *work(void *p) { job *J = p;
    for (long j = J->a; j < J->b; j++) { const uint8_t *b = J->B + j*J->n; float H[NB*4] = {0}; double tg = 0, th = 0, lg = 0, lh = 0, best = 0;
        for (int i = 0; i < J->n; i++) { float *q = H + 2*b[i]; q[0] += J->gh[2*i]; q[1] += J->gh[2*i+1]; }
        for (int c = 0; c < NB; c++) { tg += H[2*c]; th += H[2*c+1]; }
        for (int c = 0; c < NB-1; c++) { lg += H[2*c]; lh += H[2*c+1]; double q = lg*lg/(lh+J->lam) + (tg-lg)*(tg-lg)/(th-lh+J->lam); if (q > best) best = q; }
        J->out[j] = (float)(best - tg*tg/(th+J->lam)); }
    return 0; }
void gains(const uint8_t *B, long F, int n, const float *gh, double lam, float *out) {
    pthread_t t[2]; job J[2]; for (int k = 0; k < 2; k++) { J[k] = (job){B, F*k/2, F*(k+1)/2, n, gh, lam, out}; pthread_create(t+k, 0, work, J+k); } for (int k = 0; k < 2; k++) pthread_join(t[k], 0); }
