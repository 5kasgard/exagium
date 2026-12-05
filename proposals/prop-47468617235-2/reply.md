```hypothesis
We propose "label-fm", a factorization machine family that learns pairwise feature interactions via low-rank embeddings. For tabular data with mixed categorical/ordinal features, FMs capture interactions that linear models miss, often improving accuracy with modest parameter increase. We tune the latent dimension k on the 20% tuning split (last 20% of train.in). If dev accuracy does not exceed label-linear (0.8524) or inference cost per item exceeds label-linear significantly, the model does not meet the goal.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each column as 256-value lookup (ordinal: linear, categorical: one-hot style).
Learns linear weights w[j][v] and latent vectors V[j][v] (dim k).
Tunes k on last 20% of train.in, then trains on all train.
Exports: magic 0x464D31, d, k, C, bias, w[d*256], V[d*256*k] (all float32)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS_TUNE = 5
EPOCHS_FULL = 20
K_CHOICES = [4, 8, 16]  # latent dimensions to try

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_scores(X, bias, W, V, d, k):
    """X: (n, d) uint8 indices. Returns scores (n,)."""
    n = X.shape[0]
    scores = np.full(n, bias, dtype=np.float32)
    # linear part
    for j in range(d):
        scores += W[j, X[:, j]]
    # interaction part: 0.5 * ( (sum v)^2 - sum v^2 )
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v2 = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        v = V[j, X[:, j]]  # (n, k)
        sum_v += v
        sum_v2 += v * v
    interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    scores += interaction
    return scores

def train_fm(X, y, d, k, epochs, rng):
    """Train FM on given data, return bias, W, V."""
    n = X.shape[0]
    # Initialize parameters
    bias = np.float32(0.0)
    W = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]  # (b, d)
            yb = y[idx]  # (b,)
            b = len(idx)
            # Forward
            scores = np.full(b, bias, dtype=np.float32)
            sum_v = np.zeros((b, k), dtype=np.float32)
            sum_v2 = np.zeros((b, k), dtype=np.float32)
            for j in range(d):
                wj = W[j, xb[:, j]]
                scores += wj
                vj = V[j, xb[:, j]]  # (b, k)
                sum_v += vj
                sum_v2 += vj * vj
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            scores += interaction
            # Loss gradient: dL/dscore = p - y
            p = sigmoid(scores)
            grad_score = (p - yb).astype(np.float32)  # (b,)
            # Gradients
            g_bias = np.mean(grad_score)
            g_W = np.zeros_like(W)
            g_V = np.zeros_like(V)
            # For each feature j
            for j in range(d):
                xj = xb[:, j]  # (b,)
                # linear gradient
                for val in range(256):
                    mask = (xj == val)
                    if np.any(mask):
                        g_W[j, val] = np.mean(grad_score[mask])
                # interaction gradient: d/dV = (sum_v - vj) * grad_score[:,None]
                vj = V[j, xj]  # (b, k)
                factor = (sum_v - vj) * grad_score[:, None]  # (b, k)
                for val in range(256):
                    mask = (xj == val)
                    if np.any(mask):
                        g_V[j, val] = np.mean(factor[mask], axis=0)
            # Add L2 regularization
            g_W += L2 * W
            g_V += L2 * V
            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            m_hat_W = m_W / (1 - beta1 ** t)
            v_hat_W = v_W / (1 - beta2 ** t)
            W -= LR * m_hat_W / (np.sqrt(v_hat_W) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat_V = m_V / (1 - beta1 ** t)
            v_hat_V = v_V / (1 - beta2 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + eps)
    return bias, W, V

def evaluate(X, y, bias, W, V, d, k):
    scores = compute_scores(X, bias, W, V, d, k)
    preds = (scores > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "Only binary classification supported"
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    # Tune k
    best_k = K_CHOICES[0]
    best_acc = -1.0
    for k in K_CHOICES:
        bias, W, V = train_fm(X_train, y_train, d, k, EPOCHS_TUNE, rng)
        acc = evaluate(X_val, y_val, bias, W, V, d, k)
        if acc > best_acc:
            best_acc = acc
            best_k = k
    # Retrain on full data with best_k
    bias, W, V = train_fm(X, y, d, best_k, EPOCHS_FULL, rng)
    # Write weights.bin
    # Format: magic (int32), d (int32), k (int32), C (int32), bias (float32),
    #         W (d*256 float32), V (d*256*k float32)
    out = struct.pack("<4i", 0x464D31, d, best_k, C)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm family.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0..255). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || d > 256 || k > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5); // after magic,d,k,C,bias
    float bias = *p++;
    const float *W = p; p += (long)d * 256;
    const float *V = p; // p += (long)d * 256 * k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = bias;
        // linear part
        for (int j = 0; j < d; j++) score += W[(long)j * 256 + xi[j]];
        // interaction part
        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_v2, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int u = 0; u < k; u++) {
                float val = v[u];
                sum_v[u] += val;
                sum_v2[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            float sv = sum_v[u];
            inter += sv * sv - sum_v2[u];
        }
        score += 0.5f * inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```