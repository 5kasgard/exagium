/* online-logreg (queue K99): labelled-feedback mode (runner/CONTRACT.md, design B). ./infer weights.bin in.rec N
 * in.rec is interleaved x1,k1,x2,k2,... (each a record: 4-byte little-endian length, then the bytes). For each item:
 * read x_i, write its output record (1 byte: 1 iff w.f > 0) and flush, THEN read k_i and take one SGD step
 * w -= 0.05 * (sigmoid(w.f) - y) * f. f: byte b -> b / 255 * 8 - 4, then a constant 1 (bias), as train.py and
 * experiments/drift_online.py. weights.bin: d + 1 little-endian float64 (d = bytes per item). N = 0 writes nothing. */
#include <math.h>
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
    if (nw < 16 || nw % 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    int D = (int)(nw / 8), d = D - 1;   /* d features + bias */
    double *w = malloc(sizeof(double) * D), *f = malloc(sizeof(double) * D);
    for (int j = 0; j < D; j++) {   /* little-endian float64, whatever the host order */
        uint64_t u = 0;
        for (int b = 7; b >= 0; b--) u = u << 8 | wb[8 * j + b];
        union { uint64_t u; double v; } c = {u};
        w[j] = c.v;
    }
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
        if (k < 1) { fprintf(stderr, "key %ld is empty\n", i); return 3; }
        double g = 0.05 * (1.0 / (1.0 + exp(-z)) - (ki[0] ? 1.0 : 0.0));
        for (int j = 0; j < D; j++) w[j] -= g * f[j];
    }
    return 0;
}
