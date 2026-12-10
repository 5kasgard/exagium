```hypothesis
Factorization Machine (FM) with per-field embeddings (k=8) captures pairwise feature interactions that linear models miss. Adult has 14 heterogeneous fields (6 ordinal quantile bins, 8 categorical indices) where interactions (e.g., education×occupation, marital×sex) are known to be predictive. Shared embeddings + class-specific linear terms yield ~36k params. Deterministic Adam on full train should exceed label-linear's 0.8524 at ~1000 Ir/item. Failure: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy. Field-aware FM: 14 fields, 256 values each, embedding dim k=8.
Shared embeddings V[field][value][k], class-specific linear W[field][value][C] and bias b[C].
Adam lr=1e-2, L2=1e-5, batch=256, epochs=min(20, ceil(500000/n)). Exports float32 weights."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 500000, 20
MAGIC = 0x464D3132  # "FM12"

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
    assert d == 14 and C == 2

    rng = np.random.default_rng(SEED)
    # V: (d, 256, K), W: (d, 256, C), b: (C,)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    W = np.zeros((d, 256, C), np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Embeddings for this batch: (bs, d, K)
            emb = V[xb]  # (bs, d, K)
            # Linear terms: (bs, d, C)
            lin = W[xb]  # (bs, d, C)

            # Sum over fields
            sum_emb = emb.sum(axis=1)          # (bs, K)
            sum_lin = lin.sum(axis=1)          # (bs, C)
            sq_sum_emb = (emb ** 2).sum(axis=1)  # (bs, K)

            # Pairwise interaction: 0.5 * ( (sum v)^2 - sum v^2 ) per class? No, shared interaction added to both classes.
            # Standard FM: sum_{j<l} <v_j, v_l> = 0.5 * ( (sum v)^2 - sum v^2 )
            inter = 0.5 * ((sum_emb ** 2).sum(axis=1, keepdims=True) - sq_sum_emb.sum(axis=1, keepdims=True))  # (bs, 1)

            # Logits: (bs, C)
            logits = b + sum_lin + inter  # broadcast inter to both classes

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs  # (bs, C)

            # Gradients
            # b: (C,)
            gb = grad_logits.sum(axis=0)

            # W: (d, 256, C) - only touched indices get grad
            gW = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gW[j], vals, grad_logits)

            # V: (d, 256, K)
            # dL/d v_{j,v} = sum_{l != j} v_{l, x_l} * grad_logit_c (summed over c)
            # Vectorized: for each j, sum_emb_except_j = sum_emb - emb[:, j, :]
            # grad_V[j, xb[:, j]] += grad_logits.sum(axis=1, keepdims=True) * sum_emb_except_j
            gV = np.zeros_like(V)
            sum_grad = grad_logits.sum(axis=1, keepdims=True)  # (bs, 1)
            for j in range(d):
                sum_except = sum_emb - emb[:, j, :]  # (bs, K)
                contrib = sum_grad * sum_except       # (bs, K)
                vals = xb[:, j]
                np.add.at(gV[j], vals, contrib)

            # L2
            gV += L2 * V
            gW += L2 * W
            gb += L2 * b

            t += 1
            # Adam updates
            def adam_step(param, grad, m, v):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            adam_step(V, gV, mV, vV)
            adam_step(W, gW, mW, vW)
            adam_step(b, gb, mb, vb)

    # Pack weights: magic, d, K, C; then V, W, b (all float32 little-endian)
    header = struct.pack("<4i", MAGIC, d, K, C)
    out = header + V.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: 14 bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D3132, d=14, K=8, C=2; float32 V[d][256][K], W[d][256][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * K + (long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *V = (const float *)(hd + 4);
    const float *W = V + (long)d * 256 * K;
    const float *b = W + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_emb[8], sum_emb_sq[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int u = 0; u < K; u++) { sum_emb[u] = 0.0f; sum_emb_sq[u] = 0.0f; }
        logits[0] = b[0]; logits[1] = b[1];

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *vj = V + ((long)j * 256 + v) * K;
            const float *wj = W + ((long)j * 256 + v) * C;
            for (int u = 0; u < K; u++) {
                float val = vj[u];
                sum_emb[u] += val;
                sum_emb_sq[u] += val * val;
            }
            logits[0] += wj[0];
            logits[1] += wj[1];
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) {
            float diff = sum_emb[u] * sum_emb[u] - sum_emb_sq[u];
            inter += 0.5f * diff;
        }
        logits[0] += inter;
        logits[1] += inter;

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```