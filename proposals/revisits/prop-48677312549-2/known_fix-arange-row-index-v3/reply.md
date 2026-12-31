```hypothesis
We propose "label-fm": a factorization machine with per-feature-value embeddings. The adult dataset mixes ordinal and categorical features; FMs capture pairwise interactions efficiently via low-rank vectors (k=8). This should beat label-linear (0.8524) and approach label-gbdt (0.8664) while keeping inference cost O(d*k) ~ 112 FLOPs/item. If dev accuracy ≤0.8524 or instructions/item exceed label-linear by >2×, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all data.
Weights format: magic 0x464D424C, int32 d, k, C; float32 bias; float32 linear[d*256]; float32 embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning
GRID = [
    {"k": 4, "lr": 0.03, "epochs": 10},
    {"k": 8, "lr": 0.01, "epochs": 15},
    {"k": 8, "lr": 0.03, "epochs": 10},
    {"k": 16, "lr": 0.01, "epochs": 10},
]
BATCH = 64
SEED = 1
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_fm(X, y, k, lr, epochs, batch_size, rng):
    n, d = X.shape
    # Parameters
    bias = 0.0
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.uniform(-0.01, 0.01, (d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            lin_sum = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (B,)
            emb_vals = embed[np.arange(d), xb.T]  # (d, B, k)
            sum_v = emb_vals.sum(axis=0)          # (B, k)
            sum_v_sq = (emb_vals ** 2).sum(axis=0)  # (B, k)
            inter = 0.5 * np.sum(sum_v ** 2 - sum_v_sq, axis=1)  # (B,)
            logit = lin_sum + inter
            p = sigmoid(logit)
            grad_logit = p - yb  # (B,)

            # Gradients
            g_bias = grad_logit.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)

            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad_logit)
                # grad_emb = grad_logit[:, None] * (sum_v - emb_vals[j])  # (B, k)
                diff = sum_v - emb_vals[j]
                g = grad_logit[:, None] * diff
                np.add.at(g_emb[j], vals, g)

            t += 1
            # Adam updates
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= lr * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= lr * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    return bias, linear, embed


def evaluate(X, y, bias, linear, embed):
    n, d = X.shape
    k = embed.shape[2]
    lin_sum = bias + np.sum(linear[np.arange(d), X.T], axis=0)
    emb_vals = embed[np.arange(d), X.T]
    sum_v = emb_vals.sum(axis=0)
    sum_v_sq = (emb_vals ** 2).sum(axis=0)
    inter = 0.5 * np.sum(sum_v ** 2 - sum_v_sq, axis=1)
    logit = lin_sum + inter
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    # Split: last 20% for tuning
    n = len(X)
    val_start = int(n * (1 - VAL_FRAC))
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_params = None

    for cfg in GRID:
        k = cfg["k"]
        cfg_rng = np.random.default_rng(SEED + hash((k, cfg["lr"], cfg["epochs"])) % 2**32)
        bias, linear, embed = train_fm(X_train, y_train, k, cfg["lr"], cfg["epochs"], BATCH, cfg_rng)
        acc = evaluate(X_val, y_val, bias, linear, embed)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (bias, linear, embed)

    # Retrain on full data with best config (more epochs)
    final_rng = np.random.default_rng(SEED + 12345)
    bias, linear, embed = train_fm(X, y, best_cfg["k"], best_cfg["lr"], best_cfg["epochs"] + 5, BATCH, final_rng)

    # Write weights
    k = best_cfg["k"]
    magic = 0x464D424C  # "LFMB"
    header = struct.pack("<4i", magic, d, k, C)
    out = header
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype(np.float32).tobytes()
    out += embed.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x464D424C, int32 d, k, C; float32 bias; float32 linear[d*256]; float32 embed[d*256*k].
 * Each input record is d bytes; output is one byte (class 0/1). */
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
    if (nw < 16 || hd[0] != 0x464D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || d > 256 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[64], sum_v_sq[64];  // k <= 64
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float lin_sum = bias[0];
        for (int u = 0; u < k; u++) { sum_v[u] = 0.0f; sum_v_sq[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            lin_sum += linear[(long)j * 256 + val];
            const float *v = embed + ((long)j * 256 + val) * k;
            for (int u = 0; u < k; u++) {
                float vu = v[u];
                sum_v[u] += vu;
                sum_v_sq[u] += vu * vu;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += sum_v[u] * sum_v[u] - sum_v_sq[u];
        inter *= 0.5f;

        float logit = lin_sum + inter;
        pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```