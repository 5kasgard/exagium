```hypothesis
Factorization Machine (FM) with class-specific embeddings: captures pairwise feature interactions
via low-rank dot products (k=4), which are crucial for tabular data with mixed categorical/ordinal
columns. Adds only ~36k parameters (vs 3.6k for linear) and ~750 FLOPs/item (vs 719 for linear),
so it should beat label-linear's 0.8524 accuracy while staying fast. Failure: if dev accuracy
≤ 0.853 or latency > 2× label-linear, the interaction gain isn't worth the cost.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only. Input: d bytes (0-255 per feature).
Model: per-class bias, linear weights [C, d*256], embeddings [C, d*256, k]. Logit_c = b_c + sum_j W_c[j, x_j] + sum_{j1<j2} <E_c[j1, x_j1], E_c[j2, x_j2]>.
Adam lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Export: magic 0x464D5F31, d, k, C, then float32 arrays in order b[C], W[C][d*256], E[C][d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters: bias[C], linear[C, d*256], emb[C, d*256, K]
    b = np.zeros(C, np.float32)
    W = np.zeros((C, d * 256), np.float32)
    E = (rng.normal(0, 0.01, (C, d * 256, K))).astype(np.float32)

    params = [b, W, E]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_idx(idx):
        # idx: (batch,) indices into X
        xb = X[idx]  # (B, d)
        B = xb.shape[0]
        logits = np.zeros((B, C), np.float32)
        for c in range(C):
            logits[:, c] = b[c]
            # linear part
            for j in range(d):
                logits[:, c] += W[c, j * 256 + xb[:, j]]
            # pairwise interactions
            for j1 in range(d):
                v1 = xb[:, j1]
                base1 = j1 * 256
                for j2 in range(j1 + 1, d):
                    v2 = xb[:, j2]
                    base2 = j2 * 256
                    # dot product of embeddings for each example
                    for f in range(K):
                        logits[:, c] += E[c, base1 + v1, f] * E[c, base2 + v2, f]
        return logits

    def softmax_grad(logits, yy):
        # logits (B, C), yy (B,)
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            logits = forward_idx(idx)
            g = softmax_grad(logits, y[idx])

            # gradients
            gb = g.sum(axis=0).astype(np.float32)  # (C,)
            gW = np.zeros_like(W)
            gE = np.zeros_like(E)

            xb = X[idx]  # (B, d)
            B = xb.shape[0]
            for c in range(C):
                gc = g[:, c]  # (B,)
                # linear grad
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(gW[c], j * 256 + vals, gc)
                # embedding grad
                for j1 in range(d):
                    v1 = xb[:, j1]
                    base1 = j1 * 256
                    for j2 in range(j1 + 1, d):
                        v2 = xb[:, j2]
                        base2 = j2 * 256
                        for f in range(K):
                            e1 = E[c, base1 + v1, f]
                            e2 = E[c, base2 + v2, f]
                            np.add.at(gE[c, base1 + v1, f], np.arange(B), gc * e2)
                            np.add.at(gE[c, base2 + v2, f], np.arange(B), gc * e1)

            # L2 regularization on W and E (not bias)
            gW += L2 * W
            gE += L2 * E

            grads = [gb, gW, gE]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", 0x464D5F31, d, K, C)
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax of 2 logits).
 * Weights format: magic 0x464D5F31, int32 d, K, C; float32 b[C], W[C][d*256], E[C][d*256*K]. */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *b = (const float *)(hd + 4);
    const float *W = b + C;
    const float *E = W + C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit[2] = {b[0], b[1]};
        // linear part
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                logit[c] += W[c * d * 256 + j * 256 + xi[j]];
            }
        }
        // pairwise interactions
        for (int c = 0; c < C; c++) {
            for (int j1 = 0; j1 < d; j1++) {
                int base1 = j1 * 256;
                unsigned char v1 = xi[j1];
                for (int j2 = j1 + 1; j2 < d; j2++) {
                    int base2 = j2 * 256;
                    unsigned char v2 = xi[j2];
                    const float *e1 = E + c * d * 256 * K + (base1 + v1) * K;
                    const float *e2 = E + c * d * 256 * K + (base2 + v2) * K;
                    for (int f = 0; f < K; f++) {
                        logit[c] += e1[f] * e2[f];
                    }
                }
            }
        }
        unsigned char best = (logit[1] > logit[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```