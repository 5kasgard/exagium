```hypothesis
Family: label-mlp1h (one-hidden-layer MLP with ReLU, per-pixel z-score encoding, hidden size tuned on validation split).
Reason: The optdigits task has nonlinear pixel interactions; a hidden layer captures these better than a linear model. Tuning hidden size on the validation split (last 20% of train.in) ensures good capacity without overfitting.
Failure indicator: If dev accuracy ≤ 0.9613 (label-linear) or cost per item exceeds label-mlp16 (8685 Ir/item), the model does not meet goals.
```

```python
"""label-mlp1h: one-hidden-layer MLP with ReLU for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal bytes via per-position z-score (mean/std from training data).
Tunes hidden layer size H on the last 20% of train.in (file order), then retrains on all data.
Exports weights in the table-family format (magic 0x54424C31, d, H, C, T, b1, W2, b2)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [8, 16, 32, 64]  # hidden sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_ordinal(X, means, stds):
    """X: (n, d) uint8, means/stds: (d,) float64 -> Z: (n, d) float32"""
    n, d = X.shape
    Z = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        Z[:, j] = (X[:, j].astype(np.float64) - means[j]) / stds[j]
    return Z


def softmax_grad(logits, y):
    """logits: (batch, C), y: (batch,) int64 -> gradient wrt logits: (batch, C) float32"""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float64)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def train_model(X, y, H, seed, means, stds):
    """Train MLP on (X,y) with given H, return params (W1,b1,W2,b2)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    C = 10
    Z = encode_ordinal(X, means, stds).astype(np.float32)
    k = d  # because each ordinal byte becomes one feature

    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, params, means, stds):
    W1, b1, W2, b2 = params
    Z = encode_ordinal(X, means, stds).astype(np.float32)
    h = np.maximum(Z @ W1 + b1, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def build_lookup_tables(means, stds, W1):
    """means, stds: (d,) float64; W1: (d, H) float32 -> T: (d, 256, H) float32"""
    d, H = W1.shape
    T = np.empty((d, 256, H), dtype=np.float32)
    for j in range(d):
        norm = (np.arange(256, dtype=np.float64) - means[j]) / stds[j]
        T[j] = (norm[:, None] * W1[j]).astype(np.float32)
    return T


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = len(X_all)
    split = int(0.8 * n_all)  # last 20% for tuning
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    # compute encoding stats on training split
    means = X_train.mean(axis=0).astype(np.float64)
    stds = X_train.std(axis=0).astype(np.float64)
    stds[stds == 0] = 1.0

    # tune H
    best_H, best_acc = H_CANDIDATES[0], -1.0
    for H in H_CANDIDATES:
        params = train_model(X_train, y_train, H, SEED + H, means, stds)
        acc = evaluate(X_tune, y_tune, params, means, stds)
        if acc > best_acc or (acc == best_acc and H < best_H):
            best_acc, best_H = acc, H

    # retrain on all data with best_H
    means_full = X_all.mean(axis=0).astype(np.float64)
    stds_full = X_all.std(axis=0).astype(np.float64)
    stds_full[stds_full == 0] = 1.0
    params = train_model(X_all, y_all, best_H, SEED, means_full, stds_full)
    W1, b1, W2, b2 = params

    # build lookup tables
    T = build_lookup_tables(means_full, stds_full, W1)  # (d, 256, H)
    W = best_H  # because H > 0

    # pack weights: magic, d, H, C, T, b1, W2, b2
    out = struct.pack("<4i", 0x54424C31, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```