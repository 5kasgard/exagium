```hypothesis
Family: label-fm (Factorization Machine with embeddings for all 14 features).
Why: FM captures pairwise feature interactions efficiently via low-rank embeddings, which suits tabular data with mixed categorical/ordinal features. It adds only O(d*K) parameters over linear, keeping inference fast. The adult dataset has known feature interactions (e.g., education*occupation), which linear models miss.
Failure signal: If dev accuracy <= label-linear (0.8524) or inference cost exceeds label-linear by >2x, the family does not meet its goal.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes all 14 features as categorical (0..255). Uses FM with embedding size K,
linear terms, and a global bias. Trains with Adam (lr=3e-3, L2=1e-4, batch=64)
for up to 100 epochs or 600k samples. Hyperparameters (K, lr, L2) chosen on
the last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x464D5F31, d, K, C; float32 bias, linear[d*256], emb[d*256*K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, linear, emb, K):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # linear part
    lin = bias + np.sum(linear[np.arange(d)[None, :] * 256 + X], axis=1)
    # interaction part
    # emb shape (d, 256, K) -> we have flat emb (d*256, K)
    # For each example, gather embeddings for each feature
    # We'll do it in a loop over features for memory efficiency
    sum_v = np.zeros((n, K), dtype=np.float32)
    sum_sq = np.zeros((n, K), dtype=np.float32)
    for f in range(d):
        idx = X[:, f]
        v = emb[f * 256 + idx]  # (n, K)
        sum_v += v
        sum_sq += v * v
    inter = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
    return lin + inter


def train_fm(X, y, K, lr, l2, rng, n_samples=SAMPLES, max_epochs=MAX_EPOCHS, batch=BATCH):
    n, d = X.shape
    # Initialize parameters
    bias = np.float32(0.0)
    linear = np.zeros((d * 256,), dtype=np.float32)
    emb = (rng.normal(0, 0.01, size=(d * 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)

    t = 0
    epochs = min(max_epochs, math.ceil(n_samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Forward
            # linear part
            lin = bias + np.sum(linear[np.arange(d)[None, :] * 256 + xb], axis=1)
            # interaction
            sum_v = np.zeros((bs, K), dtype=np.float32)
            sum_sq = np.zeros((bs, K), dtype=np.float32)
            for f in range(d):
                v = emb[f * 256 + xb[:, f]]
                sum_v += v
                sum_sq += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
            logits = lin + inter
            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (bs,)

            # Gradients
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)

            # linear gradients
            for f in range(d):
                idx_f = xb[:, f]
                np.add.at(g_lin, f * 256 + idx_f, grad)
            g_lin /= bs
            g_lin += l2 * linear

            # embedding gradients
            # For each feature, we need (sum_v - v) * grad
            for f in range(d):
                v = emb[f * 256 + xb[:, f]]  # (bs, K)
                # (sum_v - v) shape (bs, K)
                diff = sum_v - v
                # multiply by grad[:, None]
                g = diff * grad[:, None]
                np.add.at(g_emb, f * 256 + xb[:, f], g)
            g_emb /= bs
            g_emb += l2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= lr * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= lr * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            emb -= lr * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)

    return bias, linear, emb


def evaluate(X, y, bias, linear, emb, K):
    logits = fm_forward(X, bias, linear, emb, K)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_params = None
    best_weights = None

    # Grid search
    for K in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                rng = np.random.default_rng(SEED)
                bias, linear, emb = train_fm(X_train, y_train, K, lr, l2, rng)
                acc = evaluate(X_tune, y_tune, bias, linear, emb, K)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (K, lr, l2)
                    best_weights = (bias, linear, emb)

    # Retrain on full data with best params
    K, lr, l2 = best_params
    rng = np.random.default_rng(SEED)
    bias, linear, emb = train_fm(X, y, K, lr, l2, rng)

    # Write weights.bin
    # Format: magic, d, K, C (int32), bias (float32), linear[d*256] (float32), emb[d*256*K] (float32)
    magic = 0x464D5F31  # "FM_1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0 or 1).
 * Weights format: magic 0x464D5F31, int32 d, K, C; float32 bias, linear[d*256], emb[d*256*K]. */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        // linear part
        for (int f = 0; f < d; f++) {
            score += linear[f * 256 + xi[f]];
        }
        // interaction part
        memset(sum_v, 0, sizeof(float) * K);
        memset(sum_sq, 0, sizeof(float) * K);
        for (int f = 0; f < d; f++) {
            const float *v = emb + ((long)f * 256 + xi[f]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_v[kk] += val;
                sum_sq[kk] += val * val;
            }
        }
        for (int kk = 0; kk < K; kk++) {
            score += 0.5f * (sum_v[kk] * sum_v[kk] - sum_sq[kk]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```