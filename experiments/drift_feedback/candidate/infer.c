/* online-adaptive-logreg: K99 interleaved x,k feedback contract.
 * Predict and flush before reading the key. One extra scalar tracks EWMA
 * error (beta .05), then sets learning rate .05 + .35*clip((error-.1)/.2).
 * These constants were selected on seed2026 train block1, not dev/test.
 * weights.bin: d+1 little-endian f64 warm weights, then f64 error state.
 */
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (N < 0 || nw < 24 || nw % 8 || nw / 8 >= INT_MAX) { fprintf(stderr, "bad weights size or N\n"); return 3; }
    int D = (int)(nw / 8) - 1, d = D - 1;   /* d features + bias */
    double *w = malloc(sizeof(double) * D), *f = malloc(sizeof(double) * D);
    if (!w || !f) { fprintf(stderr, "allocation failed\n"); return 3; }
    double err = 0.0;
    for (int j = 0; j <= D; j++) {   /* little-endian float64, whatever the host order */
        uint64_t u = 0;
        for (int b = 7; b >= 0; b--) u = u << 8 | wb[8 * j + b];
        union { uint64_t u; double v; } c = {u};
        if (!isfinite(c.v)) { fprintf(stderr, "non-finite weight\n"); return 3; }
        if (j == D) err = c.v; else w[j] = c.v;
    }
    if (err < 0.0 || err > 1.0) { fprintf(stderr, "invalid error state\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double z = 0.0;
        for (int j = 0; j < d; j++) { f[j] = xi[j] / 255.0 * 8.0 - 4.0; z += w[j] * f[j]; }
        f[d] = 1.0; z += w[d];
        unsigned char out[5] = {1, 0, 0, 0, z > 0.0};
        fwrite(out, 1, 5, stdout); fflush(stdout);
        const unsigned char *ki = next_rec(x, nx, &pos, &k);   /* the label arrives only after the answer */
        if (k != 1 || ki[0] > 1) { fprintf(stderr, "invalid key %ld\n", i); return 3; }
        err = .95*err + .05*(out[4] != ki[0]);
        double u = (err - .1) / .2;
        if (u < 0.0) u = 0.0;
        if (u > 1.0) u = 1.0;
        double lr = .05 + (.4-.05)*u;
        double zc = fmin(60.0,fmax(-60.0,z));
        double g = lr * (1.0 / (1.0 + exp(-zc)) - (double)ki[0]);
        for (int j = 0; j < D; j++) w[j] -= g * f[j];
    }
    free(wb); free(w); free(f); free(x);
    return 0;
}
