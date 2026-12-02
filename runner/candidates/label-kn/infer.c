/* label-kn inference (see train.py): ./infer weights.bin in.rec N
 * Input record: the context bytes (16 on `text`). Output record: 1 byte, the most probable class (lowest index on a
 * tie). Bytes map to classes by VOCAB, the `text` card's class_chars (transfer/tasks.py's vocabulary); C must match. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static uint32_t u32(const unsigned char *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

static const char VOCAB[] = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

typedef struct { uint64_t k; float v; } Entry;

static int find(const Entry *e, uint32_t n, uint64_t k, float *v) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) { uint32_t m = (lo + hi) >> 1; if (e[m].k < k) lo = m + 1; else hi = m; }
    if (lo < n && e[lo].k == k) { *v = e[lo].v; return 1; }
    return 0;
}

static uint64_t key(const uint8_t *s, int len) {
    uint64_t k = (uint64_t)len << 56;
    for (int i = 0; i < len; i++) k |= (uint64_t)s[i] << (48 - 8 * i);
    return k;
}

static Entry *table(const unsigned char **p, uint32_t n) {
    Entry *e = malloc((n ? n : 1) * sizeof(Entry));
    for (uint32_t i = 0; i < n; i++) { memcpy(&e[i].k, *p, 8); memcpy(&e[i].v, *p + 8, 4); *p += 12; }
    return e;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    if (nw < 20 || u32(w) != 0x314E4B4C) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t order = u32(w + 4), C = u32(w + 8), nc = u32(w + 12), ng = u32(w + 16);
    if (order < 1 || order > 7 || C != sizeof(VOCAB) - 1 || nw != 20 + 12L * nc + 12L * ng) {
        fprintf(stderr, "weights do not fit\n"); return 3;
    }
    const unsigned char *p = w + 20;
    Entry *ctx = table(&p, nc), *gram = table(&p, ng);
    uint8_t cls[256];
    memset(cls, 255, sizeof cls);
    for (uint32_t i = 0; i < C; i++) cls[(unsigned char)VOCAB[i]] = (uint8_t)i;
    double *prob = malloc(C * sizeof(double));
    uint8_t buf[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < order - 1) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        for (uint32_t c = 0; c < C; c++) prob[c] = 1.0 / C;
        for (uint32_t o = 1; o <= order; o++) {
            int hl = (int)o - 1;
            for (int j = 0; j < hl; j++) {
                uint8_t c = cls[xi[k - hl + j]];
                if (c == 255) { fprintf(stderr, "byte outside the classes\n"); return 3; }
                buf[j] = c;
            }
            float g;
            if (!find(ctx, nc, key(buf, hl), &g)) continue;
            for (uint32_t c = 0; c < C; c++) {
                float a = 0.0f;
                buf[hl] = (uint8_t)c;
                find(gram, ng, key(buf, hl + 1), &a);
                prob[c] = (double)a + (double)g * prob[c];
            }
        }
        uint8_t best = 0;
        for (uint32_t c = 1; c < C; c++) if (prob[c] > prob[best]) best = (uint8_t)c;
        fwrite((unsigned char[]){1, 0, 0, 0}, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
