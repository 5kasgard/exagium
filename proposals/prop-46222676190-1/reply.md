```hypothesis
Factorization Machine (label-fm) with k=4 latent factors captures pairwise pixel interactions
crucial for digit shapes (strokes, loops) at near-linear cost: O(d*k*C) vs O(d*C) for linear.
On optdigits' 64 ordinal pixels (0..16), z-scored FM should beat label-linear's 96.13% by modeling
stroke continuity while staying well below label-mlp16's 8685 Ir/item. Failure: dev accuracy ≤
label-linear or Ir/item > 2× label-linear.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items (ordinal z-scored).
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x464D4C31, d, k, C; float32 Z[d][256], W[d][C], b[C], V[d][k][C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # z-score per feature, build lookup Z[d][256]
    Z_lookup = np.zeros((d, 256), np.float32)
    Z = np.zeros((X.shape[0], d), np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        Z_lookup[j] = ((np.arange(256) - mu) / sd).astype(np.float32)
        Z[:, j] = Z_lookup[j, X[:, j]]

    n, d = Z.shape
    # params: W[d, C], b[C], V[d, K, C]
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (d, K, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    params = [W, b, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(scores, yy):
        scores = scores - scores.max(axis=1, keepdims=True)
        P = np.exp(scores); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bs = len(yy)

            # forward: linear + FM
            linear = z @ W + b  # [bs, C]
            fm = np.zeros((bs, C), np.float32)
            for f in range(K):
                V_f = V[:, f, :]  # [d, C]
                S = z @ V_f  # [bs, C]
                S2 = (z * z) @ (V_f * V_f)  # [bs, C]
                fm += 0.5 * (S * S - S2)
            scores = linear + fm

            g = softmax_grad(scores, yy)  # [bs, C]

            # gradients
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            gV = np.zeros_like(V)
            for f in range(K):
                V_f = V[:, f, :]
                S = z @ V_f  # [bs, C]
                for c in range(C):
                    # dV[:, f, c] = z.T @ (g[:, c] * (S[:, c] - z * V[:, f, c]))
                    # = z.T @ (g[:, c][:, None] * S[:, c][:, None]) - z.T @ (g[:, c][:, None] * z * V[:, f, c][None, :])
                    # = (z.T @ (g[:, c] * S[:, c])) - (z * z).T @ (g[:, c] * V[:, f, c])
                    gSc = g[:, c] * S[:, c]
                    gV[:, f, c] = z.T @ gSc - (z * z).T @ (g[:, c] * V_f[:, c])
            gV += L2 * V

            grads = [gW, gb, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += Z_lookup.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax, first max wins).
 * Weights: magic 0x464D4C31, d, K, C; float32 Z[d][256], W[d][C], b[C], V[d][K][C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t need = 16
        + (size_t)d * 256 * 4           // Z
        + (size_t)d * C * 4             // W
        + (size_t)C * 4                 // b
        + (size_t)d * K * C * 4;        // V
    if (nw != (long)need) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, need); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *Z = p; p += (size_t)d * 256;
    const float *W = p; p += (size_t)d * C;
    const float *b = p; p += C;
    const float *V = p;                 // [d][K][C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *linear = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * K * C);
    float *S2 = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) linear[c] = b[c];
        for (int f = 0; f < K; f++)
            for (int c = 0; c < C; c++)
                S[f * C + c] = S2[f * C + c] = 0.0f;

        for (int j = 0; j < d; j++) {
            float z = Z[j * 256 + xi[j]];
            for (int c = 0; c < C; c++) linear[c] += W[j * C + c] * z;
            for (int f = 0; f < K; f++) {
                for (int c = 0; c < C; c++) {
                    float v = V[((size_t)j * K + f) * C + c];
                    S[f * C + c] += v * z;
                    S2[f * C + c] += v * v * z * z;
                }
            }
        }

        unsigned char best = 0;
        float best_score = -1e30f;
        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = S[f * C + c];
                fm += 0.5f * (s * s - S2[f * C + c]);
            }
            float score = linear[c] + fm;
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```