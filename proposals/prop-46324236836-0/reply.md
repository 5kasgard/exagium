```hypothesis
Family: label-fm (Factorization Machine on raw byte features). 
Why: Adult has 14 byte features (quantized ordinal + categorical) with strong pairwise interactions (e.g., education×occupation, marital×sex). A rank-8 FM captures all pairwise interactions with only 14×256×8×2 ≈ 57k factor parameters, adding ~5× inference cost over linear but far less than MLP/GBDT. 
Failure signal: dev accuracy ≤ 0.8524 (linear) or Ir/item > 2000.
```

```python
"""Factorization Machine for tabular byte features: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Each of d=14 byte features gets a 256×C linear table and a 256×r×C factor table (r=8).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Export: magic 0x464D4C31, d, r, C; float32 linear[d][256][C], factor[d][256][r][C], bias[C]."""
import json, math, struct, sys

import numpy as np

RANK = 8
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
    d, C = X.shape[1], card["classes"]
    r = RANK
    rng = np.random.default_rng(SEED)

    # linear: (d, 256, C), factor: (d, 256, r, C), bias: (C,)
    linear = (rng.normal(0, 0.01, (d, 256, C)) / math.sqrt(d)).astype(np.float32)
    factor = (rng.normal(0, 0.01, (d, 256, r, C)) / math.sqrt(r)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [linear, factor, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yy = X[idx], y[idx]
            bsz = len(yy)

            # forward: scores (bsz, C)
            scores = bias[None, :] + np.einsum('bij,bjk->bik', np.ones((bsz, d, 1)), linear[np.arange(d)[None, :, None], xi[:, :, None], :])
            # Actually vectorized: for each sample, for each feature j, value v=xij, add linear[j,v,:]
            # Let's do it efficiently:
            scores = np.zeros((bsz, C), np.float32)
            scores += bias
            for j in range(d):
                scores += linear[j, xi[:, j], :]

            # factor part per class
            for c in range(C):
                sum_f = np.zeros((bsz, r), np.float32)
                sum_sq_f = np.zeros((bsz, r), np.float32)
                for j in range(d):
                    v = factor[j, xi[:, j], :, c]  # (bsz, r)
                    sum_f += v
                    sum_sq_f += v * v
                scores[:, c] += 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1)

            # softmax + cross entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad = (probs / bsz).astype(np.float32)  # (bsz, C)

            # gradients
            g_bias = grad.sum(axis=0)
            g_linear = np.zeros_like(linear)
            g_factor = np.zeros_like(factor)

            for j in range(d):
                vals = xi[:, j]
                for c in range(C):
                    g_linear[j, vals, c] += grad[:, c]
                # factor grads
                for c in range(C):
                    sum_f_c = np.zeros((bsz, r), np.float32)
                    for jj in range(d):
                        sum_f_c += factor[jj, xi[:, jj], :, c]
                    for jj in range(d):
                        v = factor[jj, xi[:, jj], :, c]  # (bsz, r)
                        g_factor[jj, xi[:, jj], :, c] += grad[:, c, None] * (sum_f_c - v)

            grads = [g_linear, g_factor, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # pack weights: magic, d, r, C; linear[d*256*C], factor[d*256*r*C], bias[C]
    out = struct.pack("<4i", 0x464D4C31, d, r, C)
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). 
 * Weights: magic 0x464D4C31, int32 d, r, C; float32 linear[d][256][C], factor[d][256][r][C], bias[C]. */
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
    int d = hd[1], r = hd[2], C = hd[3];
    if (d != 14 || r < 1 || r > 64 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t linear_sz = (size_t)d * 256 * C;
    size_t factor_sz = (size_t)d * 256 * r * C;
    size_t bias_sz = C;
    size_t total_floats = linear_sz + factor_sz + bias_sz;
    if (nw != 16 + 4L * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *factor = linear + linear_sz;
    const float *bias = factor + factor_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_f = malloc(sizeof(float) * r);
    float *sum_sq_f = malloc(sizeof(float) * r);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *lin = linear + ((size_t)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lin[c];
        }

        for (int c = 0; c < C; c++) {
            memset(sum_f, 0, r * sizeof(float));
            memset(sum_sq_f, 0, r * sizeof(float));
            for (int j = 0; j < d; j++) {
                const float *fac = factor + (((size_t)j * 256 + xi[j]) * r + 0) * C + c;
                for (int f = 0; f < r; f++) {
                    float v = fac[f * C];
                    sum_f[f] += v;
                    sum_sq_f[f] += v * v;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < r; f++) inter += sum_f[f] * sum_f[f] - sum_sq_f[f];
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```