/* Experimental KNL2 fixed-geometry compact slot directory. Same exact key and LUT semantics. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    if (fseek(f, 0, SEEK_END) != 0 || (*n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) { perror(p); exit(3); }
    unsigned char *b = malloc(*n ? (size_t)*n : 1);
    if (!b) { fprintf(stderr, "oom %s\n", p); exit(3); }
    if (*n && fread(b, 1, (size_t)*n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8)
               | ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static uint32_t u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "negative N\n"); return 2; }
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 32 || u32(w) != 0x324C4E4Bu) { fprintf(stderr, "bad weights\n"); free(w); return 3; }

    uint32_t order = u32(w + 4), C = u32(w + 8), tab_size = u32(w + 12);
    uint32_t shift = u32(w + 16), def_cls = u32(w + 20);
    if (order < 1 || order > 7 || C < 1 || C > 255 || def_cls >= C) {
        fprintf(stderr, "weights header invalid\n"); free(w); return 3;
    }
    uint32_t entries = u32(w + 24), kind = u32(w + 28);
    if (tab_size < 64 || (tab_size & (tab_size - 1u)) || shift < 34 || shift > 58
        || (1ULL << (64u-shift)) != tab_size || entries > tab_size || entries >= 65536
        || (kind != 1 && kind != 2)) {
        fprintf(stderr, "bad compact table geometry\n"); free(w); return 3;
    }
    uint64_t blocks = tab_size / 64u;
    uint64_t directory = kind == 1 ? 2ULL * tab_size : ((12ULL * blocks + 7ULL) & ~7ULL);
    uint64_t need = 32ULL + directory + 8ULL * entries + C + (uint64_t)C*C + C;
    if ((uint64_t)nw != need) { fprintf(stderr, "weights size mismatch\n"); free(w); return 3; }
    if (N == 0) { free(w); return 0; }
    unsigned char *x = slurp(argv[2], &nx);

    const uint16_t *ids = (const uint16_t *)(w + 32);
    const uint64_t *bits = (const uint64_t *)(w + 32);
    const uint32_t *ranks = (const uint32_t *)(w + 32 + 8ULL*blocks);
    const uint64_t *dense = (const uint64_t *)(w + 32 + directory);
    const uint8_t *lut1 = w + 32 + directory + 8ULL*entries;
    const uint8_t *lut2 = lut1 + C;
    const uint8_t *vocab = lut2 + (long)C * (long)C;

    uint8_t cls[256];
    memset(cls, 255, sizeof cls);
    for (uint32_t c = 0; c < C; c++) cls[vocab[c]] = (uint8_t)c;

    uint8_t outbuf[8192 * 5];
    size_t outpos = 0;
    const int max_hl = (int)order - 1;
    const uint32_t mask = tab_size ? (tab_size - 1u) : 0u;
    uint8_t b[6];

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < max_hl) { fprintf(stderr, "item %ld too short\n", i); free(x); free(w); return 3; }
        for (int j = 0; j < max_hl; j++) {
            uint8_t c = cls[xi[k - (uint32_t)max_hl + (uint32_t)j]];
            if (c == 255) { fprintf(stderr, "byte outside the classes\n"); free(x); free(w); return 3; }
            b[j] = c;
        }
        uint8_t best;
        if (max_hl == 0) {
            best = (uint8_t)def_cls;
        } else if (max_hl == 1) {
            best = lut1[b[0]];
        } else {
            int found = 0;
            best = 0;
            if (tab_size > 0) {
                for (int hl = max_hl; hl >= 3; hl--) {
                    uint64_t key = (uint64_t)hl << 56;
                    const uint8_t *bp = b + (max_hl - hl);
                    for (int j = 0; j < hl; j++) key |= (uint64_t)bp[j] << (48 - 8 * j);
                    uint32_t idx = (uint32_t)((key * 0x9E3779B97F4A7C15ULL) >> shift);
                    for (uint32_t pr = 0; pr < tab_size; pr++) {
                        uint64_t slot;
                        if (kind == 1) {
                            uint32_t id = ids[idx];
                            if (!id) break;
                            if (id > entries) { fprintf(stderr, "bad dense index\n"); free(x); free(w); return 3; }
                            slot = dense[id-1];
                        } else {
                            uint64_t bword = bits[idx >> 6], bit = 1ULL << (idx & 63);
                            if (!(bword & bit)) break;
                            uint64_t rank = (uint64_t)ranks[idx >> 6] + (unsigned)__builtin_popcountll(bword & (bit - 1ULL));
                            if (rank >= entries) { fprintf(stderr, "bad rank\n"); free(x); free(w); return 3; }
                            slot = dense[rank];
                        }
                        if (slot == 0) break;
                        if ((slot & ~0xFFULL) == key) {
                            best = (uint8_t)(slot & 0xFFULL);
                            found = 1;
                            break;
                        }
                        idx = (idx + 1u) & mask;
                    }
                    if (found) break;
                }
            }
            if (!found) best = lut2[(uint32_t)b[max_hl - 2] * C + b[max_hl - 1]];
        }
        outbuf[outpos] = 1; outbuf[outpos + 1] = 0; outbuf[outpos + 2] = 0;
        outbuf[outpos + 3] = 0; outbuf[outpos + 4] = best;
        outpos += 5;
        if (outpos == sizeof(outbuf)) { fwrite(outbuf, 1, outpos, stdout); outpos = 0; }
    }
    if (outpos) fwrite(outbuf, 1, outpos, stdout);
    free(x);
    free(w);
    return 0;
}

