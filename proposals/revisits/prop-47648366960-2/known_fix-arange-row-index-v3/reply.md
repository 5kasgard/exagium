```hypothesis
Factorization Machine (FM) with latent dimension k=16 captures pairwise feature interactions
efficiently, which is crucial for tabular data like Adult where interactions (e.g., education×occupation)
are predictive. It should beat the linear baseline (0.8524) and approach GBDT (0.8664) with inference
cost similar to label-linear (O(d·k) per item). If dev accuracy ≤0.8524 or instructions per item
exceed label-linear by >2×, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each feature value (0-255) with a linear weight and a k-dim latent vector.
Trains with Adam on logistic loss; hyperparameters chosen on last 20% of train.in (tuning split)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
K_CHOICES = [8, 16, 32]
LR_CHOICES = [0.01, 0.03]
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w0, W, V, k):
    """X: (n, d) uint8, W: (d, 256), V: (d, 256, k) -> logits (n,)"""
    n, d = X.shape
    # Linear part
    lin = w0 + np.sum(W[np.arange(d), X.T], axis=0)  # (n,)
    # Interaction part: 0.5 * sum_f ( (sum_j v_jf)^2 - sum_j v_jf^2 )
    inter = np.zeros(n, dtype=np.float32)
    for f in range(k):
        v_f = V[:, :, f]  # (d, 256)
        s = np.sum(v_f[np.arange(d), X.T], axis=0)  # (n,)
        s2 = np.sum(v_f[np.arange(d), X.T] ** 2, axis=0)
        inter += 0.5 * (s * s - s2)
    return lin + inter


def train_fm(X, y, w0, W, V, k, lr, l2, batch, epochs, rng):
    n, d = X.shape
    C = 2
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    max_epochs = min(epochs, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]
            yb = y[idx]
            # Forward
            logits = fm_forward(xb, w0, W, V, k)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yb  # (batch,)
            # Gradients
            g_w0 = grad.mean()
            # Linear weights gradient: for each feature j, value v, average grad over examples where x_j=v
            g_W = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_W[j, v] = grad[mask].mean() + l2 * W[j, v]
            # Latent vectors gradient
            g_V = np.zeros_like(V)
            for f in range(k):
                v_f = V[:, :, f]
                s_f = np.sum(v_f[np.arange(d), xb.T], axis=0)  # (batch,)
                for j in range(d):
                    vals = xb[:, j]
                    v_jf = v_f[j, vals]  # (batch,)
                    # derivative of 0.5*(s_f^2 - sum v^2) w.r.t v_jf = s_f - v_jf
                    g = grad * (s_f - v_jf)
                    for v in range(256):
                        mask = (vals == v)
                        if np.any(mask):
                            g_V[j, v, f] = g[mask].mean() + l2 * V[j, v, f]
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            W -= lr * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
    return w0, W, V


def accuracy(X, y, w0, W, V, k):
    logits = fm_forward(X, w0, W, V, k)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_all)
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    best_acc = -1.0
    best_cfg = None
    best_weights = None
    rng = np.random.default_rng(SEED)

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            # Initialize
            w0 = 0.0
            W = np.zeros((d, 256), dtype=np.float32)
            V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
            # Train on train split
            w0_t, W_t, V_t = train_fm(X_train, y_train, w0, W, V, k, lr, L2, BATCH, EPOCHS, rng)
            # Evaluate on tune split
            acc = accuracy(X_tune, y_tune, w0_t, W_t, V_t, k)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (k, lr)
                best_weights = (w0_t, W_t, V_t)

    # Retrain on full data with best config
    k, lr = best_cfg
    w0 = 0.0
    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    w0_f, W_f, V_f = train_fm(X_all, y_all, w0, W, V, k, lr, L2, BATCH, EPOCHS, rng)

    # Write weights.bin: magic, d, k, C, w0, W, V
    magic = 0x464D4331  # 'FMC1'
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0_f)
    out += W_f.astype("<f4").tobytes()
    out += V_f.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0-255). Output record: 1 byte class (0 or 1).
 * Weights format: magic(0x464D4331), int32 d, k, C; float32 w0; float32 W[d][256]; float32 V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D4331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        // Linear part
        for (int j = 0; j < d; j++) score += W[j * 256 + xi[j]];
        // Interaction part
        for (int f = 0; f < k; f++) {
            float sum = 0.0f, sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((long)j * 256 + xi[j]) * k + f];
                sum += v;
                sum_sq += v * v;
            }
            score += 0.5f * (sum * sum - sum_sq);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```