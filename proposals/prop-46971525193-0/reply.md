```hypothesis
Family: label-tinymlp (two-hidden-layer MLP with factorized first layer).
Why: Optdigits pixels are ordinal 0..16; a tiny MLP (e.g., 8→4 hidden units) adds non-linear feature interactions
     beyond label-linear while keeping inference cost ~600 multiply-adds (vs 640 for linear, 1184 for mlp16).
     The factorized per-pixel lookup tables retain fast inference. Tuning layer sizes on the last 20% of train
     should find a sweet spot. If dev accuracy ≤ label-linear (0.9613) or cost ≥ label-mlp16 (8685 Ir/item),
     the family does not justify itself.
```

```python
"""label-tinymlp: two-hidden-layer MLP with factorized first layer for ordinal byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: input (d) -> Dense(H1) -> ReLU -> Dense(H2) -> ReLU -> Dense(C) -> softmax.
First layer weights factorized as per-byte lookup tables T[d][256][H1] for fast inference.
Hyperparameters H1,H2 chosen on tuning split (last 20% of train.in), then retrained on all train.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Candidate (H1, H2) pairs to try on tuning split
CANDIDATES = [(4, 2), (8, 4), (12, 6), (16, 8)]
MAGIC = 0x4D4C5032  # 'MLP2'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y):
    n = X.shape[0]
    tune_size = int(0.2 * n)
    idx = np.arange(n)
    # last 20% in file order
    tune_idx = idx[-tune_size:]
    train_idx = idx[:-tune_size]
    return X[train_idx], y[train_idx], X[tune_idx], y[tune_idx]


def standardize(X):
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    return Z.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def init_params(d, H1, H2, C, rng):
    # He initialization for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / d), (d, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return [W1, b1, W2, b2, W3, b3]


def forward(Z, params):
    W1, b1, W2, b2, W3, b3 = params
    h1 = Z @ W1 + b1
    h1 = np.maximum(h1, 0)
    h2 = h1 @ W2 + b2
    h2 = np.maximum(h2, 0)
    logits = h2 @ W3 + b3
    return logits, h1, h2


def loss_and_grad(Z, y, params):
    W1, b1, W2, b2, W3, b3 = params
    n = Z.shape[0]
    logits, h1, h2 = forward(Z, params)
    # softmax cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    # gradients
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # output layer
    dW3 = h2.T @ dlogits + L2 * W3
    db3 = dlogits.sum(axis=0)
    # second hidden layer
    dh2 = dlogits @ W3.T
    dh2[h2 == 0] = 0.0  # ReLU derivative
    dW2 = h1.T @ dh2 + L2 * W2
    db2 = dh2.sum(axis=0)
    # first hidden layer
    dh1 = dh2 @ W2.T
    dh1[h1 == 0] = 0.0
    dW1 = Z.T @ dh1 + L2 * W1
    db1 = dh1.sum(axis=0)
    grads = [dW1, db1, dW2, db2, dW3, db3]
    return loss, grads


def train_mlp(Z, y, H1, H2, C, rng):
    n, d = Z.shape
    params = init_params(d, H1, H2, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            _, grads = loss_and_grad(z, yy, params)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(Z, y, params):
    logits, _, _ = forward(Z, params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def factorize_first_layer(W1, mu, sd):
    """Convert dense W1 (d x H1) to per-byte lookup table T[d][256][H1]."""
    d, H1 = W1.shape
    T = np.zeros((d, 256, H1), dtype=np.float32)
    for j in range(d):
        scale = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]
        T[j] = scale[:, None] * W1[j]  # (256, H1)
    return T


def pack_weights(d, H1, H2, C, T, b1, W2, b2, W3, b3):
    # magic, d, H1, H2, C
    header = struct.pack("<5i", MAGIC, d, H1, H2, C)
    # T: d * 256 * H1 floats
    body = T.astype("<f4").tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    body += W3.astype("<f4").tobytes()
    body += b3.astype("<f4").tobytes()
    return header + body


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Standardize on full train to get mu, sd (used for factorization later)
    Z_full, mu, sd = standardize(X)

    # Split for tuning
    Z_train, y_train, Z_tune, y_tune = split_train_tune(Z_full, y)

    best_acc = -1.0
    best_params = None
    best_H1, best_H2 = None, None

    for H1, H2 in CANDIDATES:
        params = train_mlp(Z_train, y_train, H1, H2, C, rng)
        acc = evaluate(Z_tune, y_tune, params)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_H1, best_H2 = H1, H2

    # Retrain on full data with best architecture
    final_params = train_mlp(Z_full, y, best_H1, best_H2, C, rng)
    W1, b1, W2, b2, W3, b3 = final_params

    # Factorize first layer
    T = factorize_first_layer(W1, mu, sd)

    # Pack and write
    out = pack_weights(d, best_H1, best_H2, C, T, b1, W2, b2, W3, b3)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tinymlp inference: ./infer weights.bin in.rec N
 * Two-hidden-layer MLP with factorized first layer (per-byte lookup tables).
 * Input record: d bytes (pixels). Output: one byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || H1 < 1 || H2 < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* first layer: factorized lookup */
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        /* ReLU */
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        /* second layer */
        for (int v = 0; v < H2; v++) h2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        /* ReLU */
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        /* output layer */
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```