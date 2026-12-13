```hypothesis
Family: label-pairwise (linear + adjacent-pixel products). The 8x8 optdigits images have strong local spatial structure; a linear model on z-scored pixels ignores pairwise interactions. Adding products for the 112 horizontal/vertical neighbor pairs captures stroke continuity with only ~1888 parameters (vs 640 for linear, 1210 for mlp16). Inference stays pure FLOPs (no memory-bound tables), so Ir/item should stay near label-linear (~5-7k). If dev accuracy ≤ 0.965 the local interactions add insufficient signal over per-pixel weights.
```
```python
"""label-pairwise: linear model on z-scored pixels + products of adjacent (H/V) pixel pairs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x50414952 ('PAIR'), d=64, P=112, C=10; float32 mu[d], sd[d], W_lin[d][C], W_pair[P][C], bias[C].
Adjacency fixed for 8x8: horizontal (row*8+col, row*8+col+1), vertical (row*8+col, (row+1)*8+col)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
D, C = 64, 10
# 8x8 grid adjacency
PAIRS = []
for r in range(8):
    for c in range(7):
        PAIRS.append((r * 8 + c, r * 8 + c + 1))  # horizontal
for r in range(7):
    for c in range(8):
        PAIRS.append((r * 8 + c, (r + 1) * 8 + c))  # vertical
P = len(PAIRS)  # 112
MAGIC = 0x50414952  # 'PAIR'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # z-score per pixel on training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)  # (n, D)

    # Pairwise features: Z[:,i] * Z[:,j] for each adjacent pair
    Z_pair = np.empty((n, P), dtype=np.float32)
    for p, (i, j) in enumerate(PAIRS):
        Z_pair[:, p] = Z[:, i] * Z[:, j]

    # Combined feature matrix: [Z, Z_pair] -> (n, D+P)
    Z_full = np.concatenate([Z, Z_pair], axis=1)
    K = D + P  # 176

    # Linear model on expanded features: scores = Z_full @ W + bias, W=(K,C)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            scores = z @ W + bias
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    W_lin = W[:D]      # (D, C)
    W_pair = W[D:]     # (P, C)
    out = struct.pack("<4i", MAGIC, D, P, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += W_pair.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-pairwise inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels 0..16). Output: one byte class 0..9 per record.
 * Weights: magic 'PAIR' (0x50414952), d=64, P=112, C=10; float32 mu[64], sd[64],
 *   W_lin[64][10], W_pair[112][10], bias[10]. Adjacency hardcoded for 8x8. */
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

/* Hardcoded 8x8 adjacent pairs: 56 horizontal + 56 vertical = 112 */
static const uint8_t PAIR_I[112] = {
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
static const uint8_t PAIR_J[112] = {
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x50414952) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 112 || C != 10) { fprintf(stderr, "bad weights: dims %d %d %d\n", d, P, C); return 3; }
    size_t expected = 16 + (size_t)(d + d + d * C + P * C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W_lin = sd + d;
    const float *W_pair = W_lin + (size_t)d * C;
    const float *bias = W_pair + (size_t)P * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], scores[10];

    for (long rec = 0; rec < N; rec++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", rec, k, d); return 3; }

        /* z-score pixels */
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        /* linear terms */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *w = W_lin + (size_t)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * w[c];
        }

        /* pairwise terms */
        for (int p = 0; p < P; p++) {
            float prod = z[PAIR_I[p]] * z[PAIR_J[p]];
            const float *w = W_pair + (size_t)p * C;
            for (int c = 0; c < C; c++) scores[c] += prod * w[c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```