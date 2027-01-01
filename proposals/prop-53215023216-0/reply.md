```hypothesis
The label-conv1d family adds a tiny 1D convolution (kernel 3, 8 filters) with ReLU and global max-pooling on top of per-position z-scored inputs, followed by a linear 2-class head. This captures local temporal patterns (spikes, level shifts, frequency changes) that a purely linear model misses, while adding only ~1k parameters and a few hundred FLOPs per inference. It should beat label-linear on dev accuracy; if it does not, or if its per-item CPU cost exceeds label-linear by more than 2×, the approach is not justified.
```
```python
"""label-conv1d: 1D CNN (kernel 3, 8 filters) + global max-pool + linear head for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
K = 3          # kernel size
F = 8          # number of filters
C = 2          # classes
SEED = 1
BATCH = 64
MAX_EPOCHS_FULL = 100
MAX_EPOCHS_TUNE = 30
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2_CANDIDATES = [0.0, 1e-4]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_params(X):
    """X: (n, d) uint8 -> mean, std per position (float64)"""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)

def normalize(X, mu, sd):
    return (X.astype(np.float32) - mu) / sd  # (n, d)

def conv1d_same_pad(x, W, b):
    """x: (n, d), W: (F, K), b: (F,) -> (n, d, F) after ReLU"""
    n, d = x.shape
    pad = K // 2
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for t in range(d):
            s = b[f]
            for k in range(K):
                idx = t + k - pad
                if 0 <= idx < d:
                    s += x[:, idx] * W[f, k]
            out[:, t, f] = s
    np.maximum(out, 0, out=out)  # ReLU in-place
    return out

def global_max_pool(h):
    """h: (n, d, F) -> (n, F)"""
    return h.max(axis=1)

def linear(logits, W2, b2):
    """logits: (n, F), W2: (F, C), b2: (C,) -> (n, C)"""
    return logits @ W2 + b2

def softmax_cross_entropy_grad(logits, y):
    """logits: (n, C), y: (n,) int -> gradient (n, C)"""
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # (n, C)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_one_run(X_tr, y_tr, X_val, y_val, lr, l2, epochs, rng):
    n, d = X_tr.shape
    # init
    W1 = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val = 0.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_tr[idx]
            y = y_tr[idx]
            # forward
            h = conv1d_same_pad(x, W1, b1)          # (b, d, F)
            pool = global_max_pool(h)                # (b, F)
            logits = linear(pool, W2, b2)            # (b, C)
            # loss grad
            g_logits = softmax_cross_entropy_grad(logits, y)  # (b, C)
            # backprop linear
            g_W2 = pool.T @ g_logits + l2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_pool = g_logits @ W2.T                 # (b, F)
            # backprop max-pool: route gradient to max positions
            g_h = np.zeros_like(h)
            for i in range(h.shape[0]):
                for f in range(F):
                    max_pos = np.argmax(h[i, :, f])
                    g_h[i, max_pos, f] = g_pool[i, f]
            # backprop ReLU
            g_h[h == 0] = 0.0
            # backprop conv
            g_W1 = np.zeros_like(W1)
            g_b1 = np.zeros_like(b1)
            pad = K // 2
            for f in range(F):
                for k in range(K):
                    idx_t = np.arange(d) + k - pad
                    valid = (idx_t >= 0) & (idx_t < d)
                    if np.any(valid):
                        g_W1[f, k] = np.sum(x[:, idx_t[valid]] * g_h[:, valid, f]) + l2 * W1[f, k]
                g_b1[f] = g_h[:, :, f].sum()
            # Adam update
            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        h = conv1d_same_pad(X_val, W1, b1)
        pool = global_max_pool(h)
        logits = linear(pool, W2, b2)
        val_acc = accuracy(logits, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_val, best_params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split last 20% for tuning
    split = n - n // 5
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    # compute normalization on full train (as per card: choose settings on tuning split, then train on all)
    mu, sd = zscore_params(X)
    Xn = normalize(X, mu, sd)
    Xn_tr = Xn[:split]
    Xn_val = Xn[split:]
    # grid search
    rng = np.random.default_rng(SEED)
    best_score = -1
    best_hp = None
    best_params = None
    for lr in LR_CANDIDATES:
        for l2 in L2_CANDIDATES:
            # deterministic seed per run
            run_rng = np.random.default_rng(SEED + int(lr*1e6) + int(l2*1e6))
            score, params = train_one_run(Xn_tr, y_tr, Xn_val, y_val, lr, l2, MAX_EPOCHS_TUNE, run_rng)
            if score > best_score:
                best_score = score
                best_hp = (lr, l2)
                best_params = params
    print(f"Best tune acc: {best_score:.4f} lr={best_hp[0]} l2={best_hp[1]}", file=sys.stderr)
    # retrain on full data
    lr, l2 = best_hp
    full_rng = np.random.default_rng(SEED + 12345)
    _, final_params = train_one_run(Xn, y, Xn[:1], y[:1], lr, l2, MAX_EPOCHS_FULL, full_rng)  # dummy val
    W1, b1, W2, b2 = final_params
    # pack weights
    # magic: 0x434E5631 ('CNV1')
    out = struct.pack("<5i", 0x434E5631, d, K, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (kernel 3, 8 filters) + ReLU + global max-pool + linear head. */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + F * K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        // conv1d same padding
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float s = b1[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) s += xn[idx] * W1[f * K + kk];
                }
                conv_out[t * F + f] = s > 0.0f ? s : 0.0f; // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int f = 0; f < F; f++) s += pool[f] * W2[f * C + c];
            logits[c] = s;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```