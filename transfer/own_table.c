/* A table model (linear, mlp*) with its sizes fixed when it is compiled (PLAN.md, step 3): ./program weights x.bin N > pred.bin
 * The baselines' best case, against a tree turned into its own code: every loop has a fixed length and is unrolled, eight floats are added
 * at a time, and two classes need one score, the difference. Sums run in another order than infer_table.c's, so an answer may differ where
 * two scores are equal up to rounding; own.py and the meter allow one item in a thousand.
 * Compile (own.py): gcc -O3 -march=x86-64-v3 -ffp-contract=off -DD=<bytes> -DH=<hidden, 0 = linear> -DC=<classes> own_table.c */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OUT (C == 2 ? 1 : C)                  /* scores */
#define W (H ? H : OUT)                       /* floats added per input byte */
#define VEC(n) (((n) + 7) / 8)
#define ALL _Pragma("GCC unroll 256") for     /* D and C are at most 255 here */

static void *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static float row(const float *t, int k) { return C == 2 ? t[1] - t[0] : t[k]; }   /* score k from a row of C numbers */

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: own_table weights x.bin N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), F = H ? H : C;
    const int32_t *hd = slurp(argv[1], &nw);
    if (nw != 16 + 4L * (D * 256L * F + F + (H ? (long)H * C + C : 0)) || hd[0] != 0x54424C31 || hd[1] != D || hd[2] != H || hd[3] != C) {
        fprintf(stderr, "these weights are not the ones this program was made for\n"); return 3;
    }
    const float *t = (const float *)(hd + 4), *b1 = t + D * 256L * F, *w2 = b1 + F, *b2 = w2 + (long)H * C;
    const uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    if (N < 0 || N > nx / D) { fprintf(stderr, "bad N\n"); return 2; }
    uint8_t *out = malloc(N ? N : 1);
    (void)b2;
#if H == 0 && C == 2
    float *T = malloc(sizeof(float) * D * 256), b = row(b1, 0);
    for (long k = 0; k < D * 256L; k++) T[k] = row(t + 2 * k, 0);
    for (long i = 0; i < N; i++) {
        const uint8_t *xi = x + i * D;
        float s = b;
        ALL (int j = 0; j < D; j++) s += T[j * 256 + xi[j]];
        out[i] = s > 0.0f;
    }
#else
    __m256 *T = aligned_alloc(32, 32L * D * 256 * VEC(W)), B[VEC(W)];
    float *f = (float *)T, pad[8 * VEC(W)];
    memset(T, 0, 32L * D * 256 * VEC(W));
    for (long r = 0; r < D * 256L; r++) for (int k = 0; k < W; k++) f[r * 8 * VEC(W) + k] = H ? t[r * F + k] : row(t + r * F, k);
    for (int k = 0; k < 8 * VEC(W); k++) pad[k] = k < W ? b1[k] : H ? 0.0f : -INFINITY;
    memcpy(B, pad, sizeof pad);
#if H
    __m256 V[H][VEC(OUT)], B2[VEC(OUT)], VT[VEC(H)];      /* output weights by hidden unit, or as one vector for one score */
    memset(V, 0, sizeof V); memset(VT, 0, sizeof VT);
    for (int u = 0; u < H; u++) for (int k = 0; k < OUT; k++) { ((float *)V[u])[k] = row(w2 + (long)u * C, k); if (OUT == 1) ((float *)VT)[u] = row(w2 + (long)u * C, 0); }
    for (int k = 0; k < 8 * VEC(OUT); k++) ((float *)B2)[k] = k < OUT ? row(b2, k) : -INFINITY;
#endif
    for (long i = 0; i < N; i++) {
        const uint8_t *xi = x + i * D;
        __m256 a[VEC(W)];
        ALL (int k = 0; k < VEC(W); k++) a[k] = B[k];
        ALL (int j = 0; j < D; j++) {
            const __m256 *r = T + (j * 256 + xi[j]) * VEC(W);
            ALL (int k = 0; k < VEC(W); k++) a[k] = _mm256_add_ps(a[k], r[k]);
        }
#if H
        ALL (int k = 0; k < VEC(W); k++) a[k] = _mm256_max_ps(a[k], _mm256_setzero_ps());
#if C == 2
        __m256 s = _mm256_mul_ps(a[0], VT[0]);
        ALL (int k = 1; k < VEC(W); k++) s = _mm256_add_ps(s, _mm256_mul_ps(a[k], VT[k]));
        __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        q = _mm_add_ps(q, _mm_movehl_ps(q, q)); q = _mm_add_ss(q, _mm_movehdup_ps(q));
        out[i] = _mm_cvtss_f32(q) + ((const float *)B2)[0] > 0.0f;
        continue;
#else
        __m256 z[VEC(OUT)];
        ALL (int k = 0; k < VEC(OUT); k++) z[k] = B2[k];
        ALL (int u = 0; u < H; u++) {
            __m256 h = _mm256_set1_ps(((const float *)a)[u]);
            ALL (int k = 0; k < VEC(OUT); k++) z[k] = _mm256_add_ps(z[k], _mm256_mul_ps(h, V[u][k]));
        }
        const __m256 *s = z;
#endif
#else
        const __m256 *s = a;
#endif
#if C > 2
        __m256 m = s[0];                                  /* the first of the highest scores */
        ALL (int k = 1; k < VEC(OUT); k++) m = _mm256_max_ps(m, s[k]);
        __m128 q = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        q = _mm_max_ps(q, _mm_movehl_ps(q, q)); q = _mm_max_ss(q, _mm_movehdup_ps(q)); m = _mm256_broadcastss_ps(q);
        int k = 0, hit;
        while (!(hit = _mm256_movemask_ps(_mm256_cmp_ps(s[k], m, _CMP_EQ_OQ)))) k++;
        out[i] = (uint8_t)(8 * k + __builtin_ctz(hit));
#endif
    }
#endif
    fwrite(out, 1, N, stdout);
    return 0;
}
