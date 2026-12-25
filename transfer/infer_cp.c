/* Rule family (constraint propagation) of the transfer plan: ./infer_cp weights x.bin N > pred.bin
 * x.bin holds N items of d bytes; prints N class indices as raw bytes. N = 0 is start-up only. Format: families.py, cp_bytes.
 * A rule makes its class true when its one or two input bits are on; the answer is the lowest true class, else the default.
 * So the rules are sorted by class at start-up, and the first one that fires decides. A bit (v >= t, or v == c) is one range
 * test on one byte. Rules over class or derived atoms, which train_cp never makes, are refused.
 * Compile: gcc -O2 -std=c11 -ffp-contract=off infer_cp.c -o infer_cp */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void bad(const char *why) { fprintf(stderr, "bad weights: %s\n", why); exit(3); }

typedef struct { uint16_t j[2]; uint8_t lo[2], span[2]; int32_t cls; } rule;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer_cp weights x.bin N\n"); return 2; }
    long nw, nx, N = atol(argv[3]);
    const int32_t *hd = slurp(argv[1], &nw);
    if (nw < 24 || nw % 4 || hd[0] != 0x43505244) bad("header");
    long words = nw / 4, d = hd[1], C = hd[2], nb = hd[3], nr = hd[4], dflt = hd[5];
    if (d < 1 || d > 65535 || C < 1 || C > 255 || dflt < 0 || dflt >= C || nb < 0 || nr < 0 || 6 + 3 * nb + 2 * nr > words) bad("sizes");
    const int32_t *bits = hd + 6, *first = bits + 3 * nb, *end = hd + words;
    rule *R = malloc(sizeof *R * (nr + 1));
    long m = 0;
    for (long c = 0; c < C; c++) {                       /* by class; within a class in the order they were learned */
        const int32_t *p = first;
        for (long r = 0; r < nr; r++) {
            if (end - p < 2) bad("cut off");
            long len = p[0], head = p[1] - nb;
            if (len < 1 || len > 2 || head < 0 || head >= C) bad("a rule this program does not run");
            if (end - p < 2 + len) bad("cut off");
            if (head == c) {
                for (int k = 0; k < 2; k++) {
                    long a = p[2 + (k < len ? k : 0)];   /* a one-bit rule tests its bit twice, but only when it fires */
                    if (a < 0 || a >= nb) bad("a rule this program does not run");
                    long j = bits[3 * a], kind = bits[3 * a + 1], v = bits[3 * a + 2];
                    if (j < 0 || j >= d || kind < 0 || kind > 1 || v < 0 || v > 255) bad("bit");
                    R[m].j[k] = (uint16_t)j; R[m].lo[k] = (uint8_t)v; R[m].span[k] = kind ? 0 : (uint8_t)(255 - v);
                }
                R[m++].cls = (int32_t)c;
            }
            p += 2 + len;
        }
        if (p != end) bad("bytes left over");
    }
    const uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    if (N < 0 || (N && N > nx / d)) { fprintf(stderr, "bad N\n"); return 2; }
    uint8_t *out = malloc(N ? N : 1);
    const rule *stop = R + m;
    for (long i = 0; i < N; i++) {
        const uint8_t *xi = x + i * d;
        int32_t y = (int32_t)dflt;
        for (const rule *r = R; r < stop; r++)
            if ((uint8_t)(xi[r->j[0]] - r->lo[0]) <= r->span[0] && (uint8_t)(xi[r->j[1]] - r->lo[1]) <= r->span[1]) { y = r->cls; break; }
        out[i] = (uint8_t)y;
    }
    fwrite(out, 1, N, stdout);
    return 0;
}
