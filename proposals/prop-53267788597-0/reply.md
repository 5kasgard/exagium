```hypothesis
Family: label-gam (Generalized Additive Model with per-feature lookup tables).
Why: Adult has 6 ordinal (quantile-binned) and 8 categorical features. A GAM learns a separate 1D function per feature per class, capturing non-linear ordinal effects that linear models miss, while staying extremely fast at inference (14 table lookups + 14 adds per record). The "gam" frontier entry already achieves 0.8641 at 447 Ir/item; a well-tuned implementation with smoothing on ordinal features should match or beat label-gbdt (0.8664) at ~10x lower cost.
Failure signal: If dev accuracy < 0.862 or Ir/item > 1000, the family does not deliver on its promise.
```
```python
"""label-gam: Generalized Additive Model with per-feature lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic 0x47414D31, d, C, tables[d][C][256] (float32), bias[C] (float32).
Ordinal features get Laplacian smoothing; categorical do not. Adam, fixed seed."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, SMOOTH, BATCH, MAX_EPOCHS = 0.03, 1e-3, 1e-3, 256, 50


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
    feature_types = card["input"]["types"]
    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    ordinal = np.array([t == "ordinal" for t in feature_types])

    # Initialize tables and bias
    tables = np.zeros((d, C, 256), dtype=np.float32)
    # Bias to log prior for faster convergence
    prior = np.bincount(y, minlength=C).astype(np.float32)
    bias = np.log(prior / prior.sum()).astype(np.float32)

    # Adam state
    m_tables = np.zeros_like(tables); v_tables = np.zeros_like(tables)
    m_bias = np.zeros_like(bias); v_bias = np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (bs, d)
            yb = y[idx]          # (bs,)
            bs = len(yb)

            # Scores: (bs, C)
            scores = bias[None, :] + sum(tables[j, :, xb[:, j]].T for j in range(d))

            # Softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Gradient of loss wrt scores
            grad = probs.copy()
            grad[np.arange(bs), yb] -= 1.0
            grad /= bs

            # Bias gradient
            grad_bias = grad.sum(axis=0)

            # Tables gradient
            grad_tables = np.zeros_like(tables)
            for j in range(d):
                for c in range(C):
                    np.add.at(grad_tables[j, c], xb[:, j], grad[:, c])

            # L2 regularization
            grad_tables += L2 * tables
            grad_bias += L2 * bias

            # Laplacian smoothing on ordinal features
            if SMOOTH > 0:
                for j in np.where(ordinal)[0]:
                    lap = np.zeros(256, dtype=np.float32)
                    lap[1:-1] = 2 * tables[j, :, 1:-1] - tables[j, :, :-2] - tables[j, :, 2:]
                    lap[0] = tables[j, :, 0] - tables[j, :, 1]
                    lap[-1] = tables[j, :, -1] - tables[j, :, -2]
                    grad_tables[j] += SMOOTH * lap

            t += 1
            # Adam update
            for arr, gr, m, v in [(tables, grad_tables, m_tables, v_tables),
                                   (bias, grad_bias, m_bias, v_bias)]:
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                arr -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x47414D31  # 'GAM1'
    out = struct.pack("<3i", magic, d, C)
    out += tables.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-gam inference: ./infer weights.bin in.rec N
 * Weights: magic 0x47414D31, d, C, tables[d][C][256] float32, bias[C] float32.
 * Each input record: d bytes. Output: 1 byte class index (argmax, first max wins). */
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
    if (nw < 12 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + (long)d * C * 256 * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *tables = (const float *)(hd + 3);
    const float *bias = tables + (long)d * C * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *tj = tables + ((long)j * C * 256) + xi[j] * C;
            for (int c = 0; c < C; c++) scores[c] += tj[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```