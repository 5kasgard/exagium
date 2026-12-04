```hypothesis
Family: label-fm (Factorization Machine with class-specific embeddings).
Why: Adult has 14 features (4 ordinal quantized, 10 categorical) with many pairwise interactions (e.g., education × occupation). A factorization machine captures all pairwise interactions via low-rank embeddings (k=8) while staying extremely fast: O(d·k) per class at inference. It adds only ~65k parameters (vs. ~36k for label-linear) and should surpass 0.8524 accuracy. If dev accuracy ≤0.8524 or inference cost exceeds label-linear by >2×, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Each feature (14) gets a class-specific embedding (k=8) and linear weight.
Exported as: magic 0x464D4C31, d, k, C; then per class: embeddings[d*256*k], linear_weights[d*256], bias (all float32)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 20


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters per class: embeddings (d, 256, k), linear (d, 256), bias
    E = (rng.uniform(-1, 1, (C, d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)
    L = np.zeros((C, d, 256), np.float32)
    b = np.zeros(C, np.float32)
    params = [E, L, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward
            scores = np.zeros((bs, C), np.float32)
            sum_e = np.zeros((C, bs, K), np.float32)  # for backward
            for c in range(C):
                # embeddings: (bs, d, k)
                emb = E[c, np.arange(d), xb.T].transpose(1, 0, 2)  # (bs, d, k)
                se = emb.sum(axis=1)                     # (bs, k)
                sum_e[c] = se
                inter = 0.5 * ((se * se).sum(axis=1) - (emb * emb).sum(axis=(1, 2)))
                lin = b[c] + L[c, np.arange(d), xb.T].sum(axis=0)
                scores[:, c] = lin + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs  # (bs, C)

            # Backward
            grad_E = np.zeros_like(E)
            grad_L = np.zeros_like(L)
            grad_b = np.zeros_like(b)

            for c in range(C):
                g = probs[:, c]  # (bs,)
                grad_b[c] = g.sum()
                # linear weights
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(grad_L[c, j], vals, g)
                # embeddings
                # gradient for each feature j: g * (sum_e - emb_j)
                for j in range(d):
                    vals = xb[:, j]
                    emb_j = E[c, j, vals]          # (bs, k)
                    diff = sum_e[c] - emb_j        # (bs, k)
                    grad = g[:, None] * diff       # (bs, k)
                    np.add.at(grad_E[c, j], vals, grad)

            grads = [grad_E, grad_L, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8) + LR * L2 * p

    # Write weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    for c in range(C):
        out += E[c].astype("<f4").tobytes()
        out += L[c].astype("<f4").tobytes()
        out += struct.pack("<f", b[c])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + C * ((long)d * 256 * K + (long)d * 256 + 1) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *E[2], *L[2], *b[2];
    for (int c = 0; c < C; c++) {
        E[c] = p; p += (long)d * 256 * K;
        L[c] = p; p += (long)d * 256;
        b[c] = p; p += 1;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_e[2][8], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            memset(sum_e[c], 0, K * sizeof(float));
            scores[c] = b[c][0];
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                const float *emb = E[c] + ((long)j * 256 + v) * K;
                for (int u = 0; u < K; u++) sum_e[c][u] += emb[u];
                scores[c] += L[c][(long)j * 256 + v];
            }
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                float sq_sum = sum_e[c][u] * sum_e[c][u];
                float sum_sq = 0.0f;
                for (int j = 0; j < d; j++) {
                    int v = xi[j];
                    float e = E[c][((long)j * 256 + v) * K + u];
                    sum_sq += e * e;
                }
                inter += 0.5f * (sq_sum - sum_sq);
            }
            scores[c] += inter;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```