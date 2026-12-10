```hypothesis
We propose a factorization machine (FM) of degree 2 with a small latent dimension (k=8). FMs capture pairwise feature interactions efficiently, which is crucial for tabular data with mixed categorical and ordinal features like Adult. The model is more expressive than linear models but remains fast to train and infer, with O(d*k) parameters and inference cost. We expect it to beat label-linear (0.8524) and approach label-gbdt (0.8664) while being much faster than GBDT. If it fails to exceed label-linear accuracy on dev, the hypothesis is disproven.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: int32 magic 0x464D4C31, d, k, C; float32 w0, W[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Grid search hyperparameters
CONFIGS = [
    {'k': 4, 'lr': 1e-3, 'l2': 1e-4},
    {'k': 4, 'lr': 3e-3, 'l2': 1e-4},
    {'k': 4, 'lr': 1e-3, 'l2': 1e-3},
    {'k': 4, 'lr': 3e-3, 'l2': 1e-3},
    {'k': 8, 'lr': 1e-3, 'l2': 1e-4},
    {'k': 8, 'lr': 3e-3, 'l2': 1e-4},
    {'k': 8, 'lr': 1e-3, 'l2': 1e-3},
    {'k': 8, 'lr': 3e-3, 'l2': 1e-3},
    {'k': 16, 'lr': 1e-3, 'l2': 1e-4},
    {'k': 16, 'lr': 3e-3, 'l2': 1e-4},
    {'k': 16, 'lr': 1e-3, 'l2': 1e-3},
    {'k': 16, 'lr': 3e-3, 'l2': 1e-3},
]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS_CAP = 100
BASE_SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def forward(X_batch, w0, W, V):
    """X_batch: (B, d) uint8 -> logits (B,)"""
    linear = w0 + np.sum(W[np.arange(W.shape[0]), X_batch.T], axis=0)
    V_batch = V[np.arange(V.shape[0])[:, None], X_batch.T]  # (d, B, k)
    sum_f = V_batch.sum(axis=0)
    sum_sq_f = (V_batch ** 2).sum(axis=0)
    interaction = 0.5 * np.sum(sum_f ** 2 - sum_sq_f, axis=1)
    return linear + interaction


def evaluate(X, y, w0, W, V):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 4096):
        Xb = X[s:s + 4096]
        yb = y[s:s + 4096]
        logits = forward(Xb, w0, W, V)
        pred = (logits > 0).astype(np.int64)
        correct += (pred == yb).sum()
    return correct / n


def train_fm(X, y, k, lr, l2, max_epochs, seed):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    w0 = 0.0
    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)

    m_w0 = v_w0 = 0.0
    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = Xb.shape[0]

            # Forward
            linear = w0 + np.sum(W[np.arange(d), Xb.T], axis=0)
            V_batch = V[np.arange(d)[:, None], Xb.T]  # (d, B, k)
            sum_f = V_batch.sum(axis=0)
            sum_sq_f = (V_batch ** 2).sum(axis=0)
            interaction = 0.5 * np.sum(sum_f ** 2 - sum_sq_f, axis=1)
            logits = linear + interaction
            p = 1.0 / (1.0 + np.exp(-logits))
            delta = p - yb  # (B,)

            # Gradients
            grad_w0 = delta.sum()
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)

            for j in range(d):
                indices = Xb[:, j]
                grad_W[j] += np.bincount(indices, weights=delta, minlength=256)

            for j in range(d):
                indices = Xb[:, j]
                V_j = V_batch[j]  # (B, k)
                for f in range(k):
                    weights = delta * (sum_f[:, f] - V_j[:, f])
                    grad_V[j, :, f] += np.bincount(indices, weights=weights, minlength=256)

            grad_W += 2 * l2 * W
            grad_V += 2 * l2 * V

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            W -= lr * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    return w0, W, V


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    n_train = int(0.8 * n)
    train_idx = np.arange(n_train)
    val_idx = np.arange(n_train, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    max_epochs_tune = min(MAX_EPOCHS_CAP, math.ceil(SAMPLES / n_train))

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for i, cfg in enumerate(CONFIGS):
        seed = BASE_SEED + i
        w0, W, V = train_fm(X_train, y_train, cfg['k'], cfg['lr'], cfg['l2'],
                            max_epochs_tune, seed)
        acc = evaluate(X_val, y_val, w0, W, V)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (w0, W, V)

    # Retrain on full data with best config
    max_epochs_full = min(MAX_EPOCHS_CAP, math.ceil(SAMPLES / n))
    w0, W, V = train_fm(X, y, best_cfg['k'], best_cfg['lr'], best_cfg['l2'],
                        max_epochs_full, BASE_SEED)

    # Write weights.bin
    magic = 0x464D4C31  # "FML1"
    k = best_cfg['k']
    header = struct.pack("<4i", magic, d, k, C)
    body = (np.array([w0], dtype=np.float32).tobytes() +
            W.astype(np.float32).tobytes() +
            V.astype(np.float32).tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: class index (0 or 1). */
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
    if (C != 2 || k < 1 || k > 16 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *W = w0 + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = w0[0];
        float sum_f[16] = {0};
        float sum_sq_f[16] = {0};

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            score += W[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = Vjv[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++)
            score += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);

        pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```