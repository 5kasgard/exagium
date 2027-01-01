```hypothesis
A 1D CNN with 8 filters (kernel 3) and global average pooling captures local temporal patterns (spikes, level shifts, frequency changes) better than a linear model. It adds only ~200 parameters and ~1k FLOPs/item. If dev accuracy does not exceed label-linear by ≥1%, the extra complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN (8 filters, kernel 3) + global average pooling + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Tunes lr/epochs on last 20% of train, then retrains on all."""
import json, math, struct, sys
import numpy as np

SEED = 1
NUM_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1  # same length
NUM_CLASSES = 2
# Tuning grid
LR_GRID = [0.01, 0.003, 0.001]
EPOCH_GRID = [10, 20, 30]
BATCH = 64
VAL_SPLIT = 0.2  # last 20% of train.in for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_params(X_train):
    """X_train: (n, d) uint8 -> mean, std per position (float32)"""
    Xf = X_train.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)

def normalize(X, mean, std):
    return (X.astype(np.float32) - mean) / std

def conv1d_forward(x, W, b):
    """x: (n, d), W: (F, K), b: (F,) -> (n, d, F) with padding=1"""
    n, d = x.shape
    F, K = W.shape
    pad = K // 2
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:,:,f] += xp[:, k:k+d] * W[f, k]
        out[:,:,f] += b[f]
    return np.maximum(out, 0)  # ReLU

def conv1d_backward(grad_out, x, W):
    """grad_out: (n, d, F), x: (n, d), W: (F, K) -> grad_W (F,K), grad_b (F,), grad_x (n,d)"""
    n, d = x.shape
    F, K = W.shape
    pad = K // 2
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    grad_W = np.zeros_like(W)
    grad_b = np.zeros(F, dtype=np.float32)
    grad_xp = np.zeros_like(xp)
    for f in range(F):
        grad_b[f] = grad_out[:,:,f].sum()
        for k in range(K):
            grad_W[f, k] = (grad_out[:,:,f] * xp[:, k:k+d]).sum()
            grad_xp[:, k:k+d] += grad_out[:,:,f] * W[f, k]
    grad_x = grad_xp[:, pad:pad+d]
    return grad_W, grad_b, grad_x

def linear_forward(x, W, b):
    """x: (n, F), W: (C, F), b: (C,) -> (n, C)"""
    return x @ W.T + b

def linear_backward(grad_out, x, W):
    """grad_out: (n, C), x: (n, F), W: (C, F) -> grad_W (C,F), grad_b (C,), grad_x (n,F)"""
    grad_W = grad_out.T @ x
    grad_b = grad_out.sum(axis=0)
    grad_x = grad_out @ W
    return grad_W, grad_b, grad_x

def softmax_cross_entropy_grad(logits, y):
    """logits: (n, C), y: (n,) -> grad_logits (n, C)"""
    n = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def evaluate(X, y, mean, std, params):
    W_conv, b_conv, W_fc, b_fc = params
    x = normalize(X, mean, std)
    h = conv1d_forward(x, W_conv, b_conv)  # (n, d, F)
    pooled = h.mean(axis=1)  # (n, F)
    logits = linear_forward(pooled, W_fc, b_fc)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_split(X_tr, y_tr, X_val, y_val, mean, std, lr, epochs):
    n, d = X_tr.shape
    F = NUM_FILTERS
    rng = np.random.default_rng(SEED)
    # Init
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (F, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / F), (NUM_CLASSES, F)).astype(np.float32)
    b_fc = np.zeros(NUM_CLASSES, np.float32)
    # Adam state
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val = 0.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = normalize(X_tr[idx], mean, std)
            y = y_tr[idx]
            # Forward
            h = conv1d_forward(x, W_conv, b_conv)
            pooled = h.mean(axis=1)
            logits = linear_forward(pooled, W_fc, b_fc)
            # Loss grad
            g_logits = softmax_cross_entropy_grad(logits, y)
            # Backward
            g_W_fc, g_b_fc, g_pooled = linear_backward(g_logits, pooled, W_fc)
            g_h = g_pooled[:, None, :] / x.shape[1]  # (batch, 1, F) -> broadcast to (batch, d, F)
            g_h = g_h * (h > 0)  # ReLU grad
            g_W_conv, g_b_conv, _ = conv1d_backward(g_h, x, W_conv)
            # Adam update
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(X_val, y_val, mean, std, params)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * (1 - VAL_SPLIT))
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Compute normalization on training split only
    mean, std = zscore_params(X_tr)

    # Grid search
    best_score = -1.0
    best_cfg = None
    best_params = None
    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            params, val_acc = train_split(X_tr, y_tr, X_val, y_val, mean, std, lr, epochs)
            if val_acc > best_score:
                best_score = val_acc
                best_cfg = (lr, epochs)
                best_params = params
    print(f"Best cfg: lr={best_cfg[0]}, epochs={best_cfg[1]}, val_acc={best_score:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    mean_full, std_full = zscore_params(X)
    final_params, _ = train_split(X, y, X_val, y_val, mean_full, std_full, best_cfg[0], best_cfg[1])

    # Pack weights
    W_conv, b_conv, W_fc, b_fc = final_params
    magic = 0x434E4E31  # 'CNN1'
    d = X.shape[1]
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    body = (mean_full.tobytes() + std_full.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN (8 filters, kernel 3) + global average pooling + linear. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += C * F;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) in[j] = (xi[j] - mean[j]) / std[j];
        // conv1d with padding=1 (K=3)
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) sum += in[idx] * wf[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[t * F + f];
            pooled[f] = s / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float s = b_fc[c];
            for (int f = 0; f < F; f++) s += pooled[f] * W_fc[c * F + f];
            logits[c] = s;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```