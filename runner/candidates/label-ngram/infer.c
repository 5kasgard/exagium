/* label-ngram inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes (ASCII). Output record: 1 byte (class index 0..64). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* mapping from raw ASCII byte to class index (0..64), 255 = unknown */
static const uint8_t byte_to_class[256] = {
    ['\n'] = 0, [' '] = 1, ['!'] = 2, ['$'] = 3, ['&'] = 4, ['\''] = 5,
    [','] = 6, ['-'] = 7, ['.'] = 8, ['3'] = 9, [':'] = 10, [';'] = 11,
    ['?'] = 12, ['A'] = 13, ['B'] = 14, ['C'] = 15, ['D'] = 16, ['E'] = 17,
    ['F'] = 18, ['G'] = 19, ['H'] = 20, ['I'] = 21, ['J'] = 22, ['K'] = 23,
    ['L'] = 24, ['M'] = 25, ['N'] = 26, ['O'] = 27, ['P'] = 28, ['Q'] = 29,
    ['R'] = 30, ['S'] = 31, ['T'] = 32, ['U'] = 33, ['V'] = 34, ['W'] = 35,
    ['X'] = 36, ['Y'] = 37, ['Z'] = 38, ['a'] = 39, ['b'] = 40, ['c'] = 41,
    ['d'] = 42, ['e'] = 43, ['f'] = 44, ['g'] = 45, ['h'] = 46, ['i'] = 47,
    ['j'] = 48, ['k'] = 49, ['l'] = 50, ['m'] = 51, ['n'] = 52, ['o'] = 53,
    ['p'] = 54, ['q'] = 55, ['r'] = 56, ['s'] = 57, ['t'] = 58, ['u'] = 59,
    ['v'] = 60, ['w'] = 61, ['x'] = 62, ['y'] = 63, ['z'] = 64
};

static uint64_t pack_ngram(const uint8_t *ngram, int len) {
    uint64_t key = ((uint64_t)len & 0xFF) << 56;
    for (int i = 0; i < len; i++) {
        key |= ((uint64_t)ngram[i] & 0xFF) << (48 - 8 * i);
    }
    return key;
}

/* binary search in sorted entries array */
static uint32_t find_count(const uint64_t *keys, const uint32_t *counts, uint32_t n, uint64_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo < n && keys[lo] == key) return counts[lo];
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *p = w;
    if (nw < 4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24; p += 4;
    if (magic != 0x4E47524D) { fprintf(stderr, "bad magic\n"); return 3; }
    if (nw < (long)(p - w) + 4) { fprintf(stderr, "truncated weights\n"); return 3; }
    uint32_t max_order = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24; p += 4;
    if (max_order == 0 || max_order > 16) { fprintf(stderr, "bad max_order\n"); return 3; }
    if (nw < (long)(p - w) + 4) { fprintf(stderr, "truncated weights\n"); return 3; }
    float alpha; memcpy(&alpha, p, 4); p += 4;
    float *lambdas = (float*)malloc(max_order * sizeof(float));
    if (nw < (long)(p - w) + 4*max_order) { fprintf(stderr, "truncated weights\n"); return 3; }
    for (uint32_t i = 0; i < max_order; i++) { memcpy(&lambdas[i], p, 4); p += 4; }
    uint64_t total_chars; memcpy(&total_chars, p, 8); p += 8;
    if (nw < (long)(p - w) + 4) { fprintf(stderr, "truncated weights\n"); return 3; }
    uint32_t num_entries = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24; p += 4;
    const uint32_t C = 65;
    if (nw < (long)(p - w) + 4*C) { fprintf(stderr, "truncated weights\n"); return 3; }
    uint32_t *one_gram = (uint32_t*)malloc(C * sizeof(uint32_t));
    for (uint32_t i = 0; i < C; i++) {
        one_gram[i] = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24; p += 4;
    }
    uint64_t *keys = (uint64_t*)malloc(num_entries * sizeof(uint64_t));
    uint32_t *counts = (uint32_t*)malloc(num_entries * sizeof(uint32_t));
    if (nw < (long)(p - w) + 12*num_entries) { fprintf(stderr, "truncated weights\n"); return 3; }
    for (uint32_t i = 0; i < num_entries; i++) {
        memcpy(&keys[i], p, 8); p += 8;
        counts[i] = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24; p += 4;
    }
    if ((long)(p - w) != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    float *scores = (float*)malloc(C * sizeof(float));
    uint8_t ngram_buf[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        /* convert raw bytes to class indices */
        uint8_t ctx[16];
        for (int j = 0; j < 16; j++) {
            uint8_t c = byte_to_class[xi[j]];
            if (c == 255) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[j], j); return 3; }
            ctx[j] = c;
        }
        memset(scores, 0, C * sizeof(float));
        for (uint32_t order = 1; order <= max_order; order++) {
            float lam = lambdas[order - 1];
            uint32_t count_ctx;
            if (order == 1) {
                count_ctx = (uint32_t)total_chars;
            } else {
                int start = 16 - (order - 1);
                for (int j = 0; j < order - 1; j++) ngram_buf[j] = ctx[start + j];
                uint64_t ctx_key = pack_ngram(ngram_buf, order - 1);
                count_ctx = find_count(keys, counts, num_entries, ctx_key);
                if (count_ctx == 0) continue;
            }
            for (uint32_t c = 0; c < C; c++) {
                uint32_t count_ngram;
                if (order == 1) {
                    count_ngram = one_gram[c];
                } else {
                    ngram_buf[order - 1] = c;
                    uint64_t ngram_key = pack_ngram(ngram_buf, order);
                    count_ngram = find_count(keys, counts, num_entries, ngram_key);
                }
                float prob = (count_ngram + alpha) / (count_ctx + alpha * C);
                scores[c] += lam * prob;
            }
        }
        uint8_t best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
