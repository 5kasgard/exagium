```hypothesis
Factorization Machine (label-fm) with 16 factors per class. Captures pairwise feature interactions via factorized parameters, which is crucial for tabular data with mixed categorical/ordinal columns (Adult has 9 categorical). The factor vectors per (column, value, class) model interactions efficiently without explicit crosses. Expects to beat label-linear (0.8524) by modeling interactions; if dev accuracy ≤ 0.8524, the interaction strength is insufficient for this dataset.
```

```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes each column's 256 values directly (no one-hot expansion).
Linear weights: d x 256 x C. Factor weights: d x 256 x k x C (k=16). Bias: C.
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Export: magic 0x464D4C31, d, k, C; float32 linear[d][256][C], bias[C], factor[d][256][k][C] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 16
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: linear (d,256,C), factor (d,256,K,C), bias (C)
    lin = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    fac = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [lin, fac, bias]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Linear scores: (B, C)
            lin_scores = np.zeros((B, C), np.float32)
            for j in range(d):
                lin_scores += lin[j, xb[:, j], :]

            # Factor interaction scores: (B, C)
            fac_scores = np.zeros((B, C), np.float32)
            # For each factor f, class c: sum_j v_{j,x_j,f,c} and sum_j v^2
            for f in range(K):
                # v shape (B, d, C) but we can accumulate over j
                sum_v = np.zeros((B, C), np.float32)
                sum_v2 = np.zeros((B, C), np.float32)
                for j in range(d):
                    v = fac[j, xb[:, j], f, :]  # (B, C)
                    sum_v += v
                    sum_v2 += v * v
                fac_scores += 0.5 * (sum_v * sum_v - sum_v2)

            scores = lin_scores + fac_scores + bias  # (B, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)  # (B, C)

            # Gradients
            grad_lin = np.zeros_like(lin)
            grad_fac = np.zeros_like(fac)
            grad_bias = grad_scores.sum(axis=0)

            # Linear gradient
            for j in range(d):
                np.add.at(grad_lin[j], xb[:, j], grad_scores)

            # Factor gradient
            # For each f, c: dL/dv_{j,v,f,c} = (sum_v_{i,f,c} - v_{j,v,f,c}) * dL/dscore_{i,c}
            for f in range(K):
                # Compute sum_v per sample per class: (B, C)
                sum_v = np.zeros((B, C), np.float32)
                for j in range(d):
                    sum_v += fac[j, xb[:, j], f, :]
                for j in range(d):
                    v = fac[j, xb[:, j], f, :]  # (B, C)
                    g = (sum_v - v) * grad_scores  # (B, C)
                    np.add.at(grad_fac[j, :, f, :], xb[:, j], g)

            # L2 regularization
            grad_lin += L2 * lin
            grad_fac += L2 * fac
            grad_bias += L2 * bias

            grads = [grad_lin, grad_fac, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; then linear (d*256*C), bias (C), factor (d*256*K*C)
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += lin.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    out += fac.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad params\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *bias = lin + (long)d * 256 * C;
    const float *fac = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C);
    float *sum_v2 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear + bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // Factor interactions
        for (int f = 0; f < K; f++) {
            for (int c = 0; c < C; c++) { sum_v[c] = 0.0f; sum_v2[c] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *v = fac + (((long)j * 256 + xi[j]) * K + f) * C;
                for (int c = 0; c < C; c++) {
                    float val = v[c];
                    sum_v[c] += val;
                    sum_v2[c] += val * val;
                }
            }
            for (int c = 0; c < C; c++) {
                scores[c] += 0.5f * (sum_v[c] * sum_v[c] - sum_v2[c]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```