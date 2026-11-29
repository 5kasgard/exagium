```hypothesis
Factorization Machine (label-fm): adds low-rank pairwise interactions to a linear model via small per-value embeddings.
Adult income has known feature interactions (e.g., education × occupation); FM captures them with O(d·k) inference cost.
If dev accuracy ≤ label-linear (0.8524) or instructions/item ≥ label-linear (719), the approach fails.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy. Uses last 20% of train for tuning k, lr, then trains on all.
Weights format: magic 0x464D4C31, int32 d, k, C; float32 bias; per-feature: 256 linear weights, 256×k embeddings."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
L2 = 1e-4
MOMENTUM = 0.9

# Hyperparameter grid for tuning
K_CHOICES = [2, 4, 8]
LR_CHOICES = [0.03, 0.1, 0.3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X_idx, W_lin, V, bias, k):
    """X_idx: (n, d) uint8, W_lin: (d, 256), V: (d, 256, k) -> logits (n,)"""
    n, d = X_idx.shape
    lin = bias + np.sum(W_lin[np.arange(d), X_idx.T], axis=0)  # (n,)
    # interaction: 0.5 * ( (sum_v)^2 - sum(v^2) )
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v2 = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        v = V[j, X_idx[:, j]]  # (n, k)
        sum_v += v
        sum_v2 += v * v
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    return lin + inter


def train_fm(X, y, d, k, lr, epochs, rng):
    n = X.shape[0]
    # init
    W_lin = np.zeros((d, 256), dtype=np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)
    bias = np.float32(0.0)
    # momentum buffers
    m_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V)
    m_b = np.float32(0.0)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]
            yi = y[idx]
            # forward
            lin = bias + np.sum(W_lin[np.arange(d), xi.T], axis=0)
            sum_v = np.zeros((len(idx), k), dtype=np.float32)
            sum_v2 = np.zeros((len(idx), k), dtype=np.float32)
            for j in range(d):
                v = V[j, xi[:, j]]
                sum_v += v
                sum_v2 += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logit = lin + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yi).astype(np.float32)  # (B,)

            # gradients
            # bias
            g_b = grad.mean()
            # linear
            g_W = np.zeros_like(W_lin)
            for j in range(d):
                vals = xi[:, j]
                np.add.at(g_W[j], vals, grad)
            g_W /= len(idx)
            g_W += L2 * W_lin
            # embeddings
            g_V = np.zeros_like(V)
            for j in range(d):
                vals = xi[:, j]
                v_j = V[j, vals]  # (B, k)
                # d_inter/d_v = (sum_v - v) * grad[:, None]
                factor = (sum_v - v_j) * grad[:, None]
                np.add.at(g_V[j], vals, factor)
            g_V /= len(idx)
            g_V += L2 * V

            # momentum update
            t += 1
            m_b = MOMENTUM * m_b + (1 - MOMENTUM) * g_b
            m_W = MOMENTUM * m_W + (1 - MOMENTUM) * g_W
            m_V = MOMENTUM * m_V + (1 - MOMENTUM) * g_V
            # bias correction (simple, not Adam)
            bias -= lr * m_b
            W_lin -= lr * m_W
            V -= lr * m_V

    return W_lin, V, bias


def evaluate(X, y, W_lin, V, bias, k):
    logits = fm_forward(X, W_lin, V, bias, k)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    n = X_all.shape[0]
    tune_size = int(n * TUNE_FRAC)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_tune, y_tune = X_all[tune_idx], y_all[tune_idx]

    # tuning
    best_acc = -1.0
    best_k, best_lr = K_CHOICES[0], LR_CHOICES[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            W_lin, V, bias = train_fm(X_train, y_train, d, k, lr, epochs, rng)
            acc = evaluate(X_tune, y_tune, W_lin, V, bias, k)
            if acc > best_acc:
                best_acc = acc
                best_k, best_lr = k, lr

    # final training on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_lin, V, bias = train_fm(X_all, y_all, d, best_k, best_lr, epochs, rng)

    # write weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += struct.pack("<f", bias)
    for j in range(d):
        out += W_lin[j].astype("<f4").tobytes()
        out += V[j].astype("<f4").tobytes()  # (256, k) row-major
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0 or 1).
 * Weights format: magic 0x464D4C31, int32 d, k, C; float32 bias;
 *   per feature: 256 float32 linear weights, 256*k float32 embeddings (row-major). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || k > 32) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 16 + (1 + (long)d * 256 * (1 + k)) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *W_lin = p; p += (long)d * 256;
    const float *V = p;     // d * 256 * k

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sumV[32], sumV2[32];  // k <= 32

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = bias;
        for (int m = 0; m < k; m++) { sumV[m] = 0.0f; sumV2[m] = 0.0f; }

        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            linear += W_lin[(long)j * 256 + val];
            const float *v = V + ((long)j * 256 + val) * k;
            for (int m = 0; m < k; m++) {
                float vv = v[m];
                sumV[m] += vv;
                sumV2[m] += vv * vv;
            }
        }
        float inter = 0.0f;
        for (int m = 0; m < k; m++) inter += sumV[m] * sumV[m] - sumV2[m];
        inter *= 0.5f;

        unsigned char pred = (linear + inter > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```