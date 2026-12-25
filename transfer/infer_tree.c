/* One decision tree of the transfer plan (step 3): ./infer_tree weights x.bin N > pred.bin
 * x.bin holds N items of d bytes; prints N class indices as raw bytes. N = 0 is start-up only. Format: families.py, tree_bytes.
 * A node is one range test on one byte: inside [lo, lo + span] goes to the first child ("v <= t" is lo 0, "v == c" is span 0).
 * A child below 0 is a leaf, ~child its class. A child is always a later node, so every walk ends.
 * Compile: gcc -O2 -std=c11 -ffp-contract=off infer_tree.c -o infer_tree */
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

typedef struct { uint16_t col; uint8_t lo, span; int32_t child[2]; } node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer_tree weights x.bin N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    const int32_t *hd = slurp(argv[1], &nw);
    if (nw < 20 || nw % 4 || hd[0] != 0x54524545) bad("header");
    long d = hd[1], C = hd[2], n = hd[3], root = hd[4];
    if (d < 1 || d > 65535 || C < 1 || C > 255 || n < 0 || 5 + 5 * n != nw / 4) bad("sizes");
    if (n ? root != 0 : root >= 0 || ~root >= C) bad("root");
    node *T = malloc(sizeof *T * (n + 1));
    for (long k = 0; k < n; k++) {
        const int32_t *p = hd + 5 + 5 * k;
        if (p[0] < 0 || p[0] >= d || p[1] < 0 || p[2] < 0 || p[1] > 255 || p[2] > 255 - p[1]) bad("test");
        T[k].col = (uint16_t)p[0]; T[k].lo = (uint8_t)p[1]; T[k].span = (uint8_t)p[2];
        for (int s = 0; s < 2; s++) {
            long c = p[3 + s];
            if (c >= 0 ? c <= k || c >= n : ~c >= C) bad("child");
            T[k].child[s] = (int32_t)c;
        }
    }
    const uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    if (N < 0 || N > nx / d) { fprintf(stderr, "bad N\n"); return 2; }
    uint8_t *out = malloc(N ? N : 1);
    for (long i = 0; i < N; i++) {
        const uint8_t *xi = x + i * d;
        int32_t k = (int32_t)root;
        while (k >= 0) k = T[k].child[(uint8_t)(xi[T[k].col] - T[k].lo) > T[k].span];
        out[i] = (uint8_t)~k;
    }
    fwrite(out, 1, N, stdout);
    return 0;
}
