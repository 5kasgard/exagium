```hypothesis
Family: label-fm (Factorization Machine).
Why: FM models all pairwise interactions between the 14 byte features with a small latent dimension (K=8), capturing non-linearities that linear models miss while keeping inference O(d*K) ~ 112 ops/item. Tuning on the last 20% of train selects K, lr, L2; then retrain on all data.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or instructions/item > 1000.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]
L2_CHOICES = [1e-4, 1e-3]
EPOCHS_TUNE = 20
EPOCHS_FULL = 30
BATCH_SIZE = 256
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, K, lr, L2, epochs, batch_size, seed):
    """Train FM on (X,y) with y in {-1,1}. Returns (w0, w, v)."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam moments
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_v = np.zeros_like(v); v_v = np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            X_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward pass
            linear = w0 + np.sum(w[np.arange(d), X_batch.T], axis=0)  # (B,)
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vals = X_batch[:, j]
                v_j = v[j, vals]
                sum_v += v_j
                sum_v_sq += v_j * v_j
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            score = linear + interaction

            # Gradient of logistic loss: grad_score = -y * sigmoid(-y*score)
            z = y_batch * score
            z = np.clip(z, -20, 20)
            sig = 1.0 / (1.0 + np.exp(z))
            grad_score = -y_batch * sig  # (B,)

            # Gradients
            grad_w0 = np.mean(grad_score)
            grad_w = np.zeros_like(w)
            grad_v = np.zeros_like(v)
            for j in range(d):
                vals = X_batch[:, j]
                np.add.at(grad_w[j], vals, grad_score)
                diff = sum_v - v[j, vals]
                grad_v_j = diff * grad_score[:, None]
                np.add.at(grad_v[j], vals, grad_v_j)

            # L2 regularization (skip bias)
            grad_w += L2 * w
            grad_v += L2 * v

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            w -= lr * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * grad_v
            v_v = beta2 * v_v + (1 - beta2) * grad_v * grad_v
            v -= lr * (m_v / (1 - beta1**t)) / (np.sqrt(v_v / (1 - beta2**t)) + eps)

    return w0, w, v


def evaluate_fm(X, y, w0, w, v, K):
    """y in {-1,1}, returns accuracy."""
    n, d = X.shape
    linear = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    sum_v = np.zeros((n, K), dtype=np.float32)
    sum_v_sq = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        v_j = v[j, vals]
        sum_v += v_j
        sum_v_sq += v_j * v_j
    interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    score = linear + interaction
    pred = (score > 0).astype(np.int64)
    true = (y == 1).astype(np.int64)
    return np.mean(pred == true)


def write_weights(path, d, K, C, w0, w, v):
    header = struct.pack("<4i", 0x464D31, d, K, C)  # magic 'FM1'
    w0_bytes = np.array([w0], dtype="<f4").tobytes()
    w_bytes = w.astype("<f4").tobytes()
    v_bytes = v.astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(header)
        f.write(w0_bytes)
        f.write(w_bytes)
        f.write(v_bytes)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    y_bin = 2 * y - 1  # 0->-1, 1->1

    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y_bin[train_idx]
    X_val, y_val = X[val_idx], y_bin[val_idx]

    best_acc = -1.0
    best_params = None
    best_weights = None

    for K in K_CHOICES:
        for lr in LR_CHOICES:
            for L2 in L2_CHOICES:
                w0, w, v = train_fm(X_train, y_train, K, lr, L2, EPOCHS_TUNE, BATCH_SIZE, SEED)
                acc = evaluate_fm(X_val, y_val, w0, w, v, K)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (K, lr, L2)
                    best_weights = (w0, w, v)

    # Retrain on full data with best hyperparameters
    K, lr, L2 = best_params
    w0, w, v = train_fm(X, y_bin, K, lr, L2, EPOCHS_FULL, BATCH_SIZE, SEED)
    write_weights(sys.argv[4], d, K, card["classes"], w0, w, v)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected d or C\n"); return 3; }
    long expected = 20L + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float w0 = ptr[0];
    float *w = ptr + 1;
    float *v = w + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v_sq = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int kk = 0; kk < K; kk++) {
            sum_v[kk] = 0.0f;
            sum_v_sq[kk] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            int idx = j * 256 + val;
            linear += w[idx];
            float *v_ptr = v + idx * K;
            for (int kk = 0; kk < K; kk++) {
                float vk = v_ptr[kk];
                sum_v[kk] += vk;
                sum_v_sq[kk] += vk * vk;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += sum_v[kk] * sum_v[kk] - sum_v_sq[kk];
        }
        interaction *= 0.5f;
        float score = linear + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_v);
    free(sum_v_sq);
    return 0;
}
```