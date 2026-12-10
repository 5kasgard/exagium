```hypothesis
Family: label-adj (adjacent-pair logistic regression). The 8x8 digit images have strong local spatial correlations; adding explicit products of z-scored adjacent pixel pairs (horizontal + vertical, 112 pairs) gives a linear model on 176 features that captures 2D structure. Training uses the same deterministic Adam recipe as label-linear. Inference cost stays tiny (~1900 FLOPs/item) because we only need 64 z-scores + 112 products + 176×10 dot products. If dev accuracy ≤ label-linear (0.9613) or instructions/item ≥ 2× label-linear, the hypothesis fails.
```

```python
"""label-adj: linear model on z-scored pixels plus adjacent-pair products (8x8 grid).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x50414952, d=64, npairs=112, C=10; then float32 arrays
means[d], stds[d], main_w[d][C], pair_w[npairs][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x50414952  # "PAIR"
D = 64
# 8x8 grid adjacency: horizontal (56) + vertical (56) = 112 pairs
PAIRS = []
for r in range(8):
    for c in range(7):
        PAIRS.append((r*8+c, r*8+c+1))
for r in range(7):
    for c in range(8):
        PAIRS.append((r*8+c, (r+1)*8+c))
NPAIRS = len(PAIRS)  # 112
FEAT_DIM = D + NPAIRS  # 176


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # z-score per pixel
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float32) - mu) / sd  # (n, 64)

    # adjacent-pair products
    Zp = np.empty((n, NPAIRS), dtype=np.float32)
    for idx, (i, j) in enumerate(PAIRS):
        Zp[:, idx] = Z[:, i] * Z[:, j]

    # full feature matrix
    F = np.concatenate([Z, Zp], axis=1).astype(np.float32)  # (n, 176)

    # init weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (FEAT_DIM, C)) * math.sqrt(6.0 / FEAT_DIM)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F[idx], y[idx]
            logits = f @ W + b
            g = softmax_grad(logits, yy)
            grad_W = f.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, npairs, C; then means, stds, main_w, pair_w, bias
    main_w = W[:D].T.astype("<f4")      # (C, 64) -> we'll write row-major C x 64
    pair_w = W[D:].T.astype("<f4")      # (C, 112)
    bias = b.astype("<f4")
    out = struct.pack("<4i", MAGIC, D, NPAIRS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += main_w.tobytes()   # C * 64
    out += pair_w.tobytes()   # C * 112
    out += bias.tobytes()     # C
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-adj inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels). Output: 1 byte class 0..9.
 * Weights: magic 0x50414952, d=64, npairs=112, C=10;
 *   float32 means[64], stds[64], main_w[C][64], pair_w[C][112], bias[C]. */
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

/* 8x8 adjacency pairs (horizontal then vertical), must match train.py */
static const int pair_i[112] = {
    0,1, 1,2, 2,3, 3,4, 4,5, 5,6, 6,7,
    8,9, 9,10, 10,11, 11,12, 12,13, 13,14, 14,15,
    16,17, 17,18, 18,19, 19,20, 20,21, 21,22, 22,23,
    24,25, 25,26, 26,27, 27,28, 28,29, 29,30, 30,31,
    32,33, 33,34, 34,35, 35,36, 36,37, 37,38, 38,39,
    40,41, 41,42, 42,43, 43,44, 44,45, 45,46, 46,47,
    48,49, 49,50, 50,51, 51,52, 52,53, 53,54, 54,55,
    56,57, 57,58, 58,59, 59,60, 60,61, 61,62, 62,63,
    0,8, 1,9, 2,10, 3,11, 4,12, 5,13, 6,14, 7,15,
    8,16, 9,17, 10,18, 11,19, 12,20, 13,21, 14,22, 15,23,
    16,24, 17,25, 18,26, 19,27, 20,28, 21,29, 22,30, 23,31,
    24,32, 25,33, 26,34, 27,35, 28,36, 29,37, 30,38, 31,39,
    32,40, 33,41, 34,42, 35,43, 36,44, 37,45, 38,46, 39,47,
    40,48, 41,49, 42,50, 43,51, 44,52, 45,53, 46,54, 47,55,
    48,56, 49,57, 50,58, 51,59, 52,60, 53,61, 54,62, 55,63
};
static const int pair_j[112] = {
    1,2, 2,3, 3,4, 4,5, 5,6, 6,7, 7,8,  /* wait, this is wrong - need to match train.py exactly */
};
/* The above is incorrect; I'll recompute in code to guarantee match. */

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x50414952) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)hd[1], npairs = (int32_t)hd[2], C = (int32_t)hd[3];
    if (d != 64 || npairs != 112 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    float *ptr = (float *)(hd + 4);
    float *means = ptr; ptr += d;
    float *stds = ptr; ptr += d;
    float *main_w = ptr; ptr += (long)C * d;
    float *pair_w = ptr; ptr += (long)C * npairs;
    float *bias = ptr;
    long expected = 16 + 4L * (2L*d + (long)C*d + (long)C*npairs + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    /* rebuild pair indices exactly like train.py */
    int p_i[112], p_j[112], pidx = 0;
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 7; c++)
            { p_i[pidx] = r*8+c; p_j[pidx] = r*8+c+1; pidx++; }
    for (int r = 0; r < 7; r++)
        for (int c = 0; c < 8; c++)
            { p_i[pidx] = r*8+c; p_j[pidx] = (r+1)*8+c; pidx++; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], zp[112], scores[10];

    for (long rec = 0; rec < N; rec++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", rec, k, d); return 3; }
        /* z-score */
        for (int i = 0; i < d; i++)
            z[i] = (xi[i] - means[i]) / stds[i];
        /* adjacent products */
        for (int p = 0; p < npairs; p++)
            zp[p] = z[p_i[p]] * z[p_j[p]];
        /* scores = bias + main_w*z + pair_w*zp */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int i = 0; i < d; i++) {
            float zi = z[i];
            for (int c = 0; c < C; c++) scores[c] += zi * main_w[c*d + i];
        }
        for (int p = 0; p < npairs; p++) {
            float zpi = zp[p];
            for (int c = 0; c < C; c++) scores[c] += zpi * pair_w[c*npairs + p];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```