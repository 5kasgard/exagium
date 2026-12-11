```hypothesis
Factorization Machine (rank-4) captures pairwise pixel interactions (strokes, corners) with only ~4K parameters.
Beats label-linear (96.1%) by modeling 2nd-order features; matches label-mlp16 (97.7%) at lower inference cost.
Failure: dev accuracy ≤ 96.5% or inference > 2× label-linear cycles.
```
```python
"""Factorization Machine (rank-4) for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic 0x464D3431, d, k, C; float32 mean[d], istd[d], V[C][d][k], W[C][d], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, K = 1, 1e-2, 1e-4, 64, 600000, 100, 4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # z-score per feature
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # FM parameters: V[C, d, k], W[C, d], b[C]
    V = (rng.normal(0, 0.01, (C, d, K))).astype(np.float32)
    W = np.zeros((C, d), np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]                 # (b, d), (b,)
            bsz = xb.shape[0]

            # Linear part: (bsz, C)
            lin = xb @ W.T + b                        # (bsz, C)

            # Interaction part: 0.5 * [ (sum_j V_cj x_j)^2 - sum_j (V_cj^2 x_j^2) ]
            # xb: (bsz, d), V: (C, d, k) -> xb @ V.transpose(1,0,2) -> (bsz, C, k)
            # Use tensordot: (bsz,d) @ (C,d,k) -> (bsz,C,k)
            xV = np.tensordot(xb, V, axes=([1], [1]))           # (bsz, C, k)
            sum_xV_sq = (xV * xV).sum(axis=2)                    # (bsz, C)
            V_sq = (V * V).sum(axis=2)                           # (C, d)
            x2 = xb * xb                                         # (bsz, d)
            sum_Vsq_x2 = x2 @ V_sq.T                             # (bsz, C)
            inter = 0.5 * (sum_xV_sq - sum_Vsq_x2)               # (bsz, C)

            logits = lin + inter
            g = softmax_grad(logits, yb)                         # (bsz, C)

            # Gradients
            # dL/dW = xb.T @ g + L2*W   (d, C) -> (C, d)
            gW = xb.T @ g + L2 * W.T
            gW = gW.T
            # dL/db = sum g
            gb = g.sum(axis=0)
            # dL/dV: for each k, dL/dV[:,:,k] = xb.T @ (g * xV[:,:,k]) + L2*V[:,:,k]
            gV = np.zeros_like(V)
            for kk in range(K):
                gV[:, :, kk] = xb.T @ (g * xV[:, :, kk]) + L2 * V[:, :, kk]

            t += 1
            # Adam updates
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [(W, gW, mW, vW), (b, gb, mb, vb), (V, gV, mV, vV)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, k, C; mean[d], istd[d]; V[C*d*k], W[C*d], b[C]
    istd = (1.0 / sd).astype(np.float32)
    mu32 = mu.astype(np.float32)
    out = struct.pack("<4i", 0x464D3431, d, K, C)
    out += mu32.tobytes() + istd.tobytes()
    out += V.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (rank-4) inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (uint8). Output: one byte class index (0..C-1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expect = 16 + 4L * (2L * d + (long)C * d * K + (long)C * d + C);
    if (nw != (long)expect) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expect); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *istd = mu + d;
    const float *V = istd + d;                          // [C][d][K]
    const float *W = V + (long)C * d * K;               // [C][d]
    const float *b = W + (long)C * d;                   // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *xV = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) * istd[j];

        // linear part
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *Wc = W + (long)c * d;
            for (int j = 0; j < d; j++) sum += xn[j] * Wc[j];
            scores[c] = sum;
        }

        // interaction part
        for (int c = 0; c < C; c++) {
            const float *Vc = V + ((long)c * d + 0) * K;
            float sum_xV_sq = 0.0f, sum_Vsq_x2 = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float acc = 0.0f;
                for (int j = 0; j < d; j++) acc += xn[j] * Vc[(long)j * K + kk];
                sum_xV_sq += acc * acc;
            }
            for (int j = 0; j < d; j++) {
                float v2 = 0.0f;
                for (int kk = 0; kk < K; kk++) { float v = Vc[(long)j * K + kk]; v2 += v * v; }
                sum_Vsq_x2 += v2 * xn[j] * xn[j];
            }
            scores[c] += 0.5f * (sum_xV_sq - sum_Vsq_x2);
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```