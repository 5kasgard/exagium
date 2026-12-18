```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). Anomalies are local temporal patterns (spike, level shift, frequency change) in a 64-sample sinusoid. A small 1D convolution with a few filters can detect these local deviations, while global max pooling aggregates evidence across time. This should beat label-linear (which ignores temporal structure) at similar CPU cost because the model is tiny (≈200 float parameters). Failure would be dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D convolution (kernel 3 or 5) with C filters, ReLU, global max pooling, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid to search on the tuning split (last 20% of train.in)
GRID = [
    {"C": 4, "K": 3},
    {"C": 8, "K": 3},
    {"C": 16, "K": 3},
    {"C": 4, "K": 5},
    {"C": 8, "K": 5},
    {"C": 16, "K": 5},
]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E5631  # "CNV1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    # X: (n, d) uint8 -> (n, d) float32 normalized
    return ((X.astype(np.float32) - mean) / std).astype(np.float32)


def conv1d_forward(x, W, b):
    # x: (d,) float32, W: (C, K), b: (C,) -> output: (C, d) after ReLU, padding same
    d = x.shape[0]
    C, K = W.shape
    pad = K // 2
    out = np.zeros((C, d), np.float32)
    for c in range(C):
        for i in range(d):
            s = b[c]
            for k in range(K):
                idx = i - pad + k
                if 0 <= idx < d:
                    s += x[idx] * W[c, k]
            out[c, i] = s if s > 0 else 0.0  # ReLU
    return out


def train_model(X, y, mean, std, C, K, rng, epochs):
    n, d = X.shape
    # Initialize parameters
    W = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (C, 2)) * math.sqrt(6.0 / C)).astype(np.float32)
    c = np.zeros(2, np.float32)
    params = [W, b, V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        # logits: (batch, 2), yy: (batch,)
        m = logits.max(axis=1, keepdims=True)
        p = np.exp(logits - m)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(len(yy)), yy] -= 1.0
        return (p / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (batch, d)
            yb = y[idx]
            # Forward
            # Normalize on the fly? Already normalized X.
            # Conv + ReLU
            batch_size = xb.shape[0]
            conv_out = np.zeros((batch_size, C, d), np.float32)
            for i in range(batch_size):
                conv_out[i] = conv1d_forward(xb[i], W, b)
            # Global max pooling
            pooled = conv_out.max(axis=2)  # (batch, C)
            # Linear
            logits = pooled @ V + c  # (batch, 2)
            # Loss gradient
            g = softmax_grad(logits, yb)  # (batch, 2)
            # Backprop linear
            dV = pooled.T @ g + L2 * V
            dc = g.sum(axis=0)
            dpooled = g @ V.T  # (batch, C)
            # Backprop max pooling: gradient only at max positions
            dconv = np.zeros_like(conv_out)
            for i in range(batch_size):
                for c_ in range(C):
                    max_pos = np.argmax(conv_out[i, c_])
                    dconv[i, c_, max_pos] = dpooled[i, c_]
            # Backprop ReLU
            dconv[conv_out <= 0] = 0.0
            # Backprop conv
            dW = np.zeros_like(W)
            db = np.zeros_like(b)
            for i in range(batch_size):
                xi = xb[i]
                for c_ in range(C):
                    for k in range(K):
                        pad = K // 2
                        for j in range(d):
                            idx_ = j - pad + k
                            if 0 <= idx_ < d:
                                dW[c_, k] += xi[idx_] * dconv[i, c_, j]
                    db[c_] += dconv[i, c_].sum()
            dW += L2 * W
            grads = [dW, db, dV, dc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def evaluate(X, y, params):
    W, b, V, c = params
    n = X.shape[0]
    correct = 0
    for i in range(n):
        conv_out = conv1d_forward(X[i], W, b)
        pooled = conv_out.max(axis=1)
        logits = pooled @ V + c
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X_all.shape[0]
    # Split: last 20% for tuning
    split = n - n // 5
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    # Per-position mean/std on train split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_train_n = normalize(X_train, mean, std)
    X_val_n = normalize(X_val, mean, std)

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_params = None

    for cfg in GRID:
        C, K = cfg["C"], cfg["K"]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
        params = train_model(X_train_n, y_train, mean, std, C, K, rng, epochs)
        acc = evaluate(X_val_n, y_val, params)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config
    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_n = normalize(X_all, mean_full, std_full)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params = train_model(X_full_n, y_all, mean_full, std_full, best_cfg["C"], best_cfg["K"], rng, epochs_full)

    # Export weights
    W, b, V, c = final_params
    C, K = best_cfg["C"], best_cfg["K"]
    out = struct.pack("<5i", MAGIC, d, C, K, 2)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (C filters, kernel K) + ReLU + global max pooling + linear.
 * Input record: d bytes. Output: one byte class index. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], nclasses = hd[4];
    if (nclasses != 2 || d != 64 || (K != 3 && K != 5) || C <= 0) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    // Expected weight size: 20 + 4*(d*2 + C*K + C + C*2 + 2)
    long expected = 20L + 4L * (2L * d + (long)C * K + C + 2L * C + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)C * K;
    const float *V = b + C;
    const float *c = V + (long)C * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * C * d);
    float *pooled = malloc(sizeof(float) * C);
    float *logits = malloc(sizeof(float) * 2);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Conv1D + ReLU
        int pad = K / 2;
        for (int c_ = 0; c_ < C; c_++) {
            for (int j = 0; j < d; j++) {
                float sum = b[c_];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - pad + kk;
                    if (idx >= 0 && idx < d) {
                        sum += xnorm[idx] * W[(long)c_ * K + kk];
                    }
                }
                conv_out[(long)c_ * d + j] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // Global max pooling
        for (int c_ = 0; c_ < C; c_++) {
            float mx = conv_out[(long)c_ * d];
            for (int j = 1; j < d; j++) {
                float v = conv_out[(long)c_ * d + j];
                if (v > mx) mx = v;
            }
            pooled[c_] = mx;
        }
        // Linear
        for (int cl = 0; cl < 2; cl++) {
            float sum = c[cl];
            for (int c_ = 0; c_ < C; c_++) {
                sum += pooled[c_] * V[(long)c_ * 2 + cl];
            }
            logits[cl] = sum;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```