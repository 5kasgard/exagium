```hypothesis
Family: label-fm (Factorization Machine, degree 2, latent dim k=8).
Why: Optdigits pixels have strong local correlations; a linear model misses pairwise interactions. FM captures all pairwise interactions via low-rank factorization, adding only C*d*k=5120 parameters. Inference cost is O(C*d*k) ~8x linear, still far below label-mlp16. Expected to surpass label-linear's 96.13% dev accuracy.
Failure: If dev accuracy ≤ 96.13% or inference cost exceeds label-mlp16, the hypothesis is not supported.
```

```python
"""Factorization Machine (degree 2) for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, C, k; float32 mean[d], std[d], W_lin[d*C], b[C], V[C*d*k]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    # verify all ordinal
    for t in card["input"]["types"]:
        if t != "ordinal":
            sys.exit("label-fm requires all ordinal features")

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # standardize per feature
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xz = ((Xf - mean) / std).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    # parameters
    W_lin = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (C, d, K)) * math.sqrt(6.0 / d)).astype(np.float32)

    params = [W_lin, b, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xz[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # forward: scores (B, C)
            scores = x @ W_lin + b   # linear part
            # FM part
            for c in range(C):
                v_sum = x @ V[c]                 # (B, K)
                v_sq_sum = (x * x) @ (V[c] * V[c])  # (B, K)
                fm = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
                scores[:, c] += fm

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B   # (B, C)

            # gradients
            # W_lin: (d, C) += x.T @ grad_scores
            grad_W = x.T @ grad_scores + L2 * W_lin
            grad_b = grad_scores.sum(axis=0) + L2 * b
            grad_V = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c:c+1]  # (B, 1)
                v_sum = x @ V[c]           # (B, K)
                # d/dV = g * ( x[:,:,None] * (v_sum[:,None,:] - x[:,:,None] * V[c][None,:,:]) )
                # vectorized over batch and features
                # (B, d, K) = g[:,:,None] * x[:,:,None] * (v_sum[:,None,:] - x[:,:,None] * V[c][None,:,:])
                diff = v_sum[:, None, :] - x[:, :, None] * V[c][None, :, :]  # (B, d, K)
                grad_V[c] = (g[:, :, None] * x[:, :, None] * diff).sum(axis=0) + L2 * V[c]

            grads = [grad_W, grad_b, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    magic = 0x464D4C31  # "FML1" little-endian
    out = struct.pack("<4i", magic, d, C, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal 0..255). Output: one byte class index. */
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
    int d = hd[1], C = hd[2], K = hd[3];
    if (d <= 0 || C <= 0 || K <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    /* expected file size: 16 + 4*(2d + d*C + C + C*d*K) */
    long expected = 16L + 4L * (2L*d + (long)d*C + C + (long)C*d*K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *Wlin = std + d;
    const float *bias = Wlin + (long)d * C;
    const float *V    = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    float *v_sum = malloc(sizeof(float) * K);
    float *v_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_std[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int j = 0; j < d; j++) {
                scores[c] += Wlin[(long)j * C + c] * x_std[j];
            }
            /* FM part */
            for (int f = 0; f < K; f++) {
                v_sum[f] = 0.0f;
                v_sq_sum[f] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                float xj = x_std[j];
                for (int f = 0; f < K; f++) {
                    float v = V[((long)c * d + j) * K + f];
                    v_sum[f] += xj * v;
                    v_sq_sum[f] += xj * xj * v * v;
                }
            }
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                fm += v_sum[f] * v_sum[f] - v_sq_sum[f];
            }
            scores[c] += 0.5f * fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```