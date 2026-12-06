```hypothesis
Family: label-spatial. Adds pairwise interactions between adjacent pixels (8x8 grid) to logistic regression.
Why: Optdigits pixels have strong local correlation; adjacent interactions capture stroke continuities that per-pixel linear models miss.
Expected: Accuracy > 0.9613 (label-linear) with ~3x inference cost. Fails if accuracy ≤ label-linear or cost exceeds label-mlp16.
```
```python
"""label-spatial: logistic regression with adjacent-pixel interactions for 8x8 grid.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x53504154, d, E, C; float32 Enc[d][256], T_lin[d][256][C], W_inter[E][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53504154  # 'SPAT'
GRID_H, GRID_W = 8, 8
D = GRID_H * GRID_W  # 64
# adjacent edges: horizontal + vertical
EDGES = []
for r in range(GRID_H):
    for c in range(GRID_W - 1):
        EDGES.append((r * GRID_W + c, r * GRID_W + c + 1))
for r in range(GRID_H - 1):
    for c in range(GRID_W):
        EDGES.append((r * GRID_W + c, (r + 1) * GRID_W + c))
E = len(EDGES)  # 112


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # encode: ordinal -> z-score
    rng = np.random.default_rng(SEED)
    mu = np.zeros(D, np.float64)
    sd = np.zeros(D, np.float64)
    for j in range(D):
        v = X[:, j].astype(np.float64)
        mu[j] = v.mean()
        sd[j] = v.std()
        if sd[j] == 0:
            sd[j] = 1.0
    Z = (X.astype(np.float64) - mu) / sd  # (n, D)

    # interaction features
    Z_inter = np.empty((n, E), np.float64)
    for e, (i, j) in enumerate(EDGES):
        Z_inter[:, e] = Z[:, i] * Z[:, j]

    Z_full = np.concatenate([Z, Z_inter], axis=1).astype(np.float32)  # (n, D+E)
    k = Z_full.shape[1]

    # linear model on full features
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # split weights
    W_lin = W[:D]      # (D, C)
    W_inter = W[D:]    # (E, C)

    # build lookup tables
    Enc = np.empty((D, 256), np.float32)
    T_lin = np.empty((D, 256, C), np.float32)
    for j in range(D):
        vals = np.arange(256, dtype=np.float32)
        enc = (vals - mu[j]) / sd[j]
        Enc[j] = enc
        T_lin[j] = enc[:, None] * W_lin[j]  # (256, C)

    # write weights.bin
    hdr = struct.pack("<4i", MAGIC, D, E, C)
    out = hdr
    out += Enc.astype("<f4").tobytes()
    out += T_lin.astype("<f4").tobytes()
    out += W_inter.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spatial infer: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 grid). Output: 1-byte class.
 * Weights: magic 0x53504154, d=64, E=112, C=10; float32 Enc[d][256], T_lin[d][256][C], W_inter[E][C], b[C]. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* 8x8 grid edges: horizontal then vertical, row-major */
static const int edge_i[112] = {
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
static const int edge_j[112] = {
    1,2, 2,3, 3,4, 4,5, 5,6, 6,7, 7,8,
    9,10, 10,11, 11,12, 12,13, 13,14, 14,15, 15,16,
    17,18, 18,19, 19,20, 20,21, 21,22, 22,23, 23,24,
    25,26, 26,27, 27,28, 28,29, 29,30, 30,31, 31,32,
    33,34, 34,35, 35,36, 36,37, 37,38, 38,39, 39,40,
    41,42, 42,43, 43,44, 44,45, 45,46, 46,47, 47,48,
    49,50, 50,51, 51,52, 52,53, 53,54, 54,55, 55,56,
    57,58, 58,59, 59,60, 60,61, 61,62, 62,63, 63,64,
    8,16, 9,17, 10,18, 11,19, 12,20, 13,21, 14,22, 15,23,
    16,24, 17,25, 18,26, 19,27, 20,28, 21,29, 22,30, 23,31,
    24,32, 25,33, 26,34, 27,35, 28,36, 29,37, 30,38, 31,39,
    32,40, 33,41, 34,42, 35,43, 36,44, 37,45, 38,46, 39,47,
    40,48, 41,49, 42,50, 43,51, 44,52, 45,53, 46,54, 47,55,
    48,56, 49,57, 50,58, 51,59, 52,60, 53,61, 54,62, 55,63
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53504154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 64 || E != 112 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * C + (long)E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Enc = (const float *)(hd + 4);
    const float *T_lin = Enc + (long)d * 256;
    const float *W_inter = T_lin + (long)d * 256 * C;
    const float *b = W_inter + (long)E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *enc = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            enc[j] = Enc[(long)j * 256 + xi[j]];
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        /* linear part via table lookup */
        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }

        /* interaction part */
        for (int e = 0; e < E; e++) {
            int ii = edge_i[e], jj = edge_j[e];
            float prod = enc[ii] * enc[jj];
            const float *w = W_inter + (long)e * C;
            for (int c = 0; c < C; c++) scores[c] += prod * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```