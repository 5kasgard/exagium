```hypothesis
Family: label-fm (factorization machine with low-rank pairwise interactions).
Why: Adult has 14 categorical fields where interactions (e.g., education × occupation) are predictive. FM adds only d·256·k parameters (k=8 → ~57k) and computes interactions in O(d·k) time, staying fast.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear's 719 Ir/item.
```

```python
"""Factorization Machine for tabular label tasks with byte features.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: each of the d bytes is a categorical index 0..255. Model: w0 + sum_j w_{j,x_j} + sum_{j<l} <V_{j,x_j}, V_{l,x_l}>.
Exported as float32: magic 0x464D4C31, d, k, C; w0; linear[d][256]; factor[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = [(4, 0.03, 1e-4), (8, 0.03, 1e-4), (16, 0.03, 1e-4),
        (4, 0.01, 1e-3), (8, 0.01, 1e-3), (16, 0.01, 1e-3)]
TUNE_EPOCHS, FINAL_EPOCHS, BATCH, SAMPLES = 30, 100, 64, 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def init_params(d, k, rng, pos_ratio):
    w0 = np.array([math.log(pos_ratio / (1 - pos_ratio))], dtype=np.float32)
    linear = np.zeros((d, 256), dtype=np.float32)
    factor = (rng.normal(0, 1.0 / math.sqrt(k), (d, 256, k)).astype(np.float32))
    return w0, linear, factor


def forward(X, w0, linear, factor):
    n, d = X.shape
    k = factor.shape[2]
    score = np.full(n, w0[0], dtype=np.float32)
    sum_vec = np.zeros((n, k), dtype=np.float32)
    sum_sq = np.zeros(n, dtype=np.float32)
    for j in range(d):
        v = X[:, j]
        score += linear[j, v]
        f = factor[j, v]          # (n, k)
        sum_vec += f
        sum_sq += np.sum(f * f, axis=1)
    inter = 0.5 * (np.sum(sum_vec * sum_vec, axis=1) - sum_sq)
    return score + inter


def backward(X, y, p, w0, linear, factor, l2):
    n, d = X.shape
    k = factor.shape[2]
    grad = p - y                       # (n,)
    dw0 = grad.mean()
    dlinear = np.zeros_like(linear)
    dfactor = np.zeros_like(factor)
    sum_vec = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        v = X[:, j]
        f = factor[j, v]
        sum_vec += f
    for j in range(d):
        v = X[:, j]
        f = factor[j, v]
        # gradient for factor[j,v] = grad * (sum_vec - f)
        g = grad[:, None] * (sum_vec - f)          # (n, k)
        # accumulate per value
        for val in range(256):
            mask = (v == val)
            if np.any(mask):
                dlinear[j, val] = grad[mask].mean()
                dfactor[j, val] = g[mask].mean(axis=0)
        sum_vec -= f
    # L2 regularization
    dlinear += l2 * linear
    dfactor += l2 * factor
    return dw0, dlinear, dfactor


def train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, epochs, rng):
    d = X_tr.shape[1]
    pos_ratio = max(y_tr.mean(), 1e-3)
    w0, linear, factor = init_params(d, k, rng, pos_ratio)
    params = [w0, linear, factor]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    max_steps = min(epochs * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    for _ in range(max_steps):
        idx = rng.permutation(n)[:BATCH]
        Xb, yb = X_tr[idx], y_tr[idx]
        score = forward(Xb, w0, linear, factor)
        p = sigmoid(score)
        dw0, dlinear, dfactor = backward(Xb, yb, p, w0, linear, factor, l2)
        grads = [np.array([dw0], np.float32), dlinear, dfactor]
        t += 1
        for i, (p_arr, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p_arr -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    val_score = forward(X_val, w0, linear, factor)
    val_pred = (val_score > 0).astype(np.int64)
    acc = (val_pred == y_val).mean()
    return acc, (w0, linear, factor)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for k, lr, l2 in GRID:
        acc, params = train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, TUNE_EPOCHS, rng)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, (k, lr, l2), params

    k, lr, l2 = best_cfg
    w0, linear, factor = train_fm(X, y, X_val, y_val, k, lr, l2, FINAL_EPOCHS, rng)[1]

    # write weights
    magic = 0x464D4C31
    C = card["classes"]
    out = struct.pack("<4i", magic, d, k, C)
    out += w0.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (each 0..255). Output: one byte class (0 or 1). */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || d < 1 || nw != 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * k)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w0 = (const float *)(hd + 4);
    const float *linear = w0 + 1;
    const float *factor = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = (float *)malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0[0];
        memset(sum_vec, 0, sizeof(float) * k);
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *vec = factor + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float f = vec[u];
                sum_vec[u] += f;
                sum_sq += f * f;
            }
        }
        float sum_vec_sq = 0.0f;
        for (int u = 0; u < k; u++) sum_vec_sq += sum_vec[u] * sum_vec[u];
        score += 0.5f * (sum_vec_sq - sum_sq);
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(sum_vec);
    return 0;
}
```