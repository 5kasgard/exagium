/* Generic confidence-gated Stage-1 label-linear -> Stage-2 label-gbdt cascade (queue P12):
 * ./infer cascade.weights.bin in.rec N
 * MAGIC_CAS1 = 0x31534143: <u32 magic, f32 tau, u32 lin_len, u32 gbdt_len> + lin_blob + gbdt_blob.
 * Stage 1 uses packed label-linear weights (0x54424C31, H==0); escalates to Stage 2 label-gbdt
 * (0x31544447) iff top1_logit - top2_logit < tau. Exits 0 cleanly on N==0 (F053). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC_CAS1 0x31534143u
#define MAGIC_TBL1 0x54424C31
#define MAGIC_GBDT 0x31544447

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    if (fseek(f, 0, SEEK_END) != 0 || (*n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) { perror(p); exit(3); }
    unsigned char *b = malloc(*n ? (size_t)*n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (*n && fread(b, 1, (size_t)*n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, unsigned char v) {
    unsigned char h[5] = {1, 0, 0, 0, v};
    fwrite(h, 1, 5, f);
}

typedef struct { int16_t f; uint8_t thr, pad; int32_t l, r; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *raw = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad cascade header\n"); return 3; }

    uint32_t cas_magic = 0, lin_len = 0, gbdt_len = 0;
    float tau = 0.0f;
    memcpy(&cas_magic, raw, 4);
    memcpy(&tau, raw + 4, 4);
    memcpy(&lin_len, raw + 8, 4);
    memcpy(&gbdt_len, raw + 12, 4);
    if (cas_magic != MAGIC_CAS1 || nw != 16L + (long)lin_len + (long)gbdt_len) {
        fprintf(stderr, "bad cascade weights size\n");
        return 3;
    }

    const unsigned char *lin_buf = raw + 16;
    if (lin_len < 16) { fprintf(stderr, "bad linear blob\n"); return 3; }
    int32_t lhd[4];
    memcpy(lhd, lin_buf, 16);
    int d = lhd[1], H = lhd[2], C = lhd[3];
    if (lhd[0] != MAGIC_TBL1 || H != 0 || d < 1 || C < 2 || C > 256 ||
        (long)lin_len != 16L + 4L * ((long)d * 256 * C + C)) {
        fprintf(stderr, "bad linear dims\n");
        return 3;
    }
    long nT = (long)d * 256 * C;
    float *T = malloc(4L * nT), *b1 = malloc(4L * C);
    if (!T || !b1) { fprintf(stderr, "oom\n"); return 3; }
    memcpy(T, lin_buf + 16, 4L * nT);
    memcpy(b1, lin_buf + 16 + 4L * nT, 4L * C);

    const unsigned char *gb_buf = lin_buf + lin_len;
    if (gbdt_len < 20) { fprintf(stderr, "bad gbdt blob\n"); return 3; }
    int32_t ghd[5];
    memcpy(ghd, gb_buf, 20);
    int C2 = ghd[1], nt = ghd[2], nn = ghd[3], nl = ghd[4];
    if (ghd[0] != MAGIC_GBDT || C2 != C || nt < 0 || nn < 1 || nl < 1 ||
        (long)gbdt_len != 20L + 4L * C + 12L * nn + 4L * nt + 4L * nl * C) {
        fprintf(stderr, "bad gbdt dims\n");
        return 3;
    }
    float *base = malloc(4L * C), *leaf = malloc(4L * nl * C);
    Node *node = malloc(sizeof(Node) * (size_t)nn);
    int32_t *root = malloc(4L * (nt ? nt : 1));
    if (!base || !leaf || !node || !root) { fprintf(stderr, "oom\n"); return 3; }
    long o = 20;
    memcpy(base, gb_buf + o, 4L * C); o += 4L * C;
    for (int k = 0; k < nn; k++, o += 12) {
        memcpy(&node[k].f, gb_buf + o, 2);
        node[k].thr = gb_buf[o + 2];
        node[k].pad = 0;
        memcpy(&node[k].l, gb_buf + o + 4, 4);
        memcpy(&node[k].r, gb_buf + o + 8, 4);
        if (node[k].f >= 0 ? (node[k].l < 0 || node[k].l >= nn || node[k].r < 0 || node[k].r >= nn)
                           : (node[k].l < 0 || node[k].l >= nl)) {
            fprintf(stderr, "bad node %d\n", k);
            return 3;
        }
    }
    memcpy(root, gb_buf + o, 4L * nt); o += 4L * nt;
    memcpy(leaf, gb_buf + o, 4L * nl * C);
    for (int t = 0; t < nt; t++) {
        if (root[t] < 0 || root[t] >= nn) { fprintf(stderr, "bad root\n"); return 3; }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(4L * C), *s = malloc(4L * C);
    if (!sc || !s) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) sc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        float best_v = sc[0], second_v = -3.402823466e38f;
        for (int c = 1; c < C; c++) {
            if (sc[c] > best_v) {
                second_v = best_v;
                best_v = sc[c];
                best = (unsigned char)c;
            } else if (sc[c] > second_v) {
                second_v = sc[c];
            }
        }
        if ((best_v - second_v) >= tau) {
            put_rec(stdout, best);
            continue;
        }

        for (int c = 0; c < C; c++) s[c] = base[c];
        for (int t = 0; t < nt; t++) {
            int idx = root[t], steps = 0;
            while (node[idx].f >= 0) {
                if (node[idx].f >= (int)k || ++steps > 64) {
                    fprintf(stderr, "bad tree or item %ld\n", i);
                    return 3;
                }
                idx = xi[node[idx].f] <= node[idx].thr ? node[idx].l : node[idx].r;
            }
            const float *v = leaf + (long)node[idx].l * C;
            for (int c = 0; c < C; c++) s[c] += v[c];
        }
        unsigned char gbest = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[gbest]) gbest = (unsigned char)c;
        put_rec(stdout, gbest);
    }

    free(sc); free(s); free(x);
    free(base); free(leaf); free(node); free(root);
    free(T); free(b1); free(raw);
    return 0;
}
