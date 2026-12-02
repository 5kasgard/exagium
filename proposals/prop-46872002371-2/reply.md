```hypothesis
Factorization Machine (FM) with class-specific embeddings captures pairwise feature interactions (e.g., education × occupation) critical for Adult, while shared linear terms keep parameters low. Precomputed embedding tables yield O(d·k) inference (d=14, k=8 → ~450 ops/item), faster than label-mlp16. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 2325 (label-mlp16), the family fails.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Each feature value gets a k-dim embedding per class.
Linear weights per (class, feature, value). Exports: magic 0x464D3130, d, k, C; float32 bias[C], W_lin[C][d][256], V[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # params: bias[C], W_lin[C][d][256], V[C][d][256][K]
    bias = np.zeros(C, np.float32)
    W_lin = np.zeros((C, d, 256), np.float32)
    V = (rng.uniform(-0.01, 0.01, (C, d, 256, K)) * math.sqrt(6.0 / K)).astype(np.float32)

    params = [bias, W_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # linear term: (C, B)
        lin = bias[:, None]  # (C,1)
        for c in range(C):
            for j in range(d):
                lin[c] += W_lin[c, j, xb[:, j]]
        # interaction term per class
        inter = np.zeros((C, B), np.float32)
        for c in range(C):
            # sum_v = sum_j V[c,j,x_j]  (B, K)
            sum_v = np.zeros((B, K), np.float32)
            sum_v2 = np.zeros((B, K), np.float32)
            for j in range(d):
                v = V[c, j, xb[:, j]]  # (B, K)
                sum_v += v
                sum_v2 += v * v
            inter[c] = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
        return lin + inter  # (C, B)

    def softmax_grad(logits, yb):
        # logits: (C, B), yb: (B,)
        B = logits.shape[1]
        logits = logits - logits.max(axis=0, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=0, keepdims=True)
        probs[yb, np.arange(B)] -= 1.0
        return (probs / B).astype(np.float32)  # (C, B)

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = forward(xb)  # (C, B)
            g = softmax_grad(logits, yb)  # (C, B)

            # gradients
            g_bias = g.sum(axis=1)  # (C,)
            g_W = np.zeros_like(W_lin)
            g_V = np.zeros_like(V)

            for c in range(C):
                gc = g[c]  # (B,)
                # linear grad
                for j in range(d):
                    np.add.at(g_W[c, j], xb[:, j], gc)
                # interaction grad
                # dL/dV[c,j,v] = gc * (sum_v - V[c,j,v]) for each sample where x_j=v
                sum_v = np.zeros((xb.shape[0], K), np.float32)
                for j in range(d):
                    sum_v += V[c, j, xb[:, j]]
                for j in range(d):
                    v_j = V[c, j, xb[:, j]]  # (B, K)
                    grad_v = gc[:, None] * (sum_v - v_j)  # (B, K)
                    np.add.at(g_V[c, j], xb[:, j], grad_v)

            grads = [g_bias, g_W, g_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export
    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights: magic 0x464D3130, int32 d, K, C; float32 bias[C], W_lin[C][d][256], V[C][d][256][K]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    long expected = 16L
        + 4L * C
        + 4L * C * d * 256
        + 4L * C * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W_lin = bias + C;
    const float *V = W_lin + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        // linear
        for (int c = 0; c < C; c++) {
            const float *w = W_lin + (long)c * d * 256;
            for (int j = 0; j < d; j++) scores[c] += w[j * 256 + xi[j]];
        }
        // interaction per class
        for (int c = 0; c < C; c++) {
            memset(sum_v, 0, sizeof(float) * K);
            memset(sum_v2, 0, sizeof(float) * K);
            const float *vc = V + (long)c * d * 256 * K;
            for (int j = 0; j < d; j++) {
                const float *v = vc + (long)j * 256 * K + (long)xi[j] * K;
                for (int f = 0; f < K; f++) {
                    float vf = v[f];
                    sum_v[f] += vf;
                    sum_v2[f] += vf * vf;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += sum_v[f] * sum_v[f] - sum_v2[f];
            scores[c] += 0.5f * inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```