```hypothesis
Factorization Machine (FM) with latent dimension k=2 captures pairwise feature interactions
that the linear model misses, while keeping inference cost near linear (O(d*k) per item).
Adult has 14 mixed-type features; quantile binning makes them all categorical with 256 values.
An FM with k=2 adds ~2*14*256*2 ≈ 28k parameters and ~80 extra ops/item vs label-linear.
If dev accuracy does not exceed label-linear's 0.8524, it shows interactions are weak or k=2
is too small for this dataset.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each byte value (0..255) per column is a categorical feature.
Model: w0[c] + sum_j w[col][val][c] + 0.5 * sum_l ( (sum_j V[col][val][l][c])^2 - sum_j V[col][val][l][c]^2 )
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)). Deterministic seed 1.
Exports: magic 0x464D3231, d, k, C; float32 w0[C], w[d][256][C], V[d][256][k][C] (row-major)."""
import json, math, struct, sys

import numpy as np

K = 2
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K, C)) * 0.01).astype(np.float32)

    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)

            # forward
            # linear part: (b, C)
            lin = w0 + np.sum(w[xb, np.arange(d)[:, None], :], axis=1)
            # interaction part: for each class and latent dim
            # V[xb] shape (b, d, K, C)
            Vxb = V[xb, np.arange(d)[:, None], :, :]   # (b, d, K, C)
            sum_v = Vxb.sum(axis=1)                    # (b, K, C)
            sum_v_sq = (Vxb * Vxb).sum(axis=1)         # (b, K, C)
            inter = 0.5 * ((sum_v * sum_v) - sum_v_sq).sum(axis=1)  # (b, C)
            scores = lin + inter                       # (b, C)

            # softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_scores = probs / len(yb)              # (b, C)

            # gradients
            # w0 grad: (C,)
            gw0 = grad_scores.sum(axis=0).astype(np.float32)
            # w grad: (d, 256, C)
            gw = np.zeros((d, 256, C), np.float32)
            for j in range(d):
                np.add.at(gw[j], xb[:, j], grad_scores)
            # V grad: (d, 256, K, C)
            gV = np.zeros((d, 256, K, C), np.float32)
            for j in range(d):
                # grad_V[i,l,c] = grad_scores[i,c] * (sum_v[i,l,c] - V[j, xb[i,j], l, c])
                # sum_v shape (b, K, C)
                diff = sum_v - V[j, xb[:, j], :, :]    # (b, K, C)
                grad_V_j = grad_scores[:, None, :] * diff  # (b, K, C)
                for l in range(K):
                    np.add.at(gV[j, :, l, :], xb[:, j], grad_V_j[:, l, :])

            grads = [gw0, gw, gV]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2 regularization (weight decay)
                p -= LR * L2 * p

    # pack weights
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16
        + (long)C * 4
        + (long)d * 256 * C * 4
        + (long)d * 256 * K * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w  = p; p += (long)d * 256 * C;
    const float *V  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_v  = malloc(K * C * sizeof(float));
    float *sum_v_sq = malloc(K * C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // linear part
        for (int c = 0; c < C; c++) scores[c] = w0[c];
        for (int j = 0; j < d; j++) {
            const float *w_row = w + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w_row[c];
        }

        // interaction part
        for (int c = 0; c < C; c++) {
            for (int l = 0; l < K; l++) {
                sum_v[l * C + c] = 0.0f;
                sum_v_sq[l * C + c] = 0.0f;
            }
        }
        for (int j = 0; j < d; j++) {
            const float *V_row = V + ((long)j * 256 + xi[j]) * K * C;
            for (int c = 0; c < C; c++) {
                for (int l = 0; l < K; l++) {
                    float v = V_row[l * C + c];
                    sum_v[l * C + c] += v;
                    sum_v_sq[l * C + c] += v * v;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            for (int l = 0; l < K; l++) {
                float sv = sum_v[l * C + c];
                scores[c] += 0.5f * (sv * sv - sum_v_sq[l * C + c]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```