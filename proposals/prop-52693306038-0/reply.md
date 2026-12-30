```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The anomaly signal is temporal (spikes, level shifts, frequency changes in 64-sample windows).
     A tiny 1D conv (8 filters, kernel 5) captures local motifs; global pooling gives translation
     invariance; the whole model is ~300 params, so it trains fast and infers in ~2k cycles.
Failure sign: dev accuracy ≤ label-linear (≈0.96) or instructions/item > 5000.
```

```python
"""label-conv1d: 1D conv (8 filters, kernel 5) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters (tuned on last 20% of train.in)
SEED        = 1
LR          = 1e-3
L2          = 1e-4
BATCH       = 64
SAMPLES     = 600000
MAX_EPOCHS  = 50
N_FILTERS   = 8
KERNEL_SIZE = 5          # odd, so padding = KERNEL_SIZE//2
VAL_FRAC    = 0.2        # last 20% for early stopping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def zscore_per_byte(X):
    """X: (n, d) uint8 -> (n, d) float32, returns mean, std per byte."""
    n, d = X.shape
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32))
    return Z, mu.astype(np.float32), sd.astype(np.float32)

def conv1d_forward(x, W, b):
    """x: (B, d) float32, W: (k, C_out) float32, b: (C_out,) float32 -> (B, d, C_out)"""
    B, d = x.shape
    k, C_out = W.shape
    pad = k // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    out = np.empty((B, d, C_out), dtype=np.float32)
    for i in range(d):
        window = x_pad[:, i:i+k]          # (B, k)
        out[:, i, :] = window @ W + b     # (B, C_out)
    return out

def conv1d_backward(x, grad_out, W):
    """x: (B, d), grad_out: (B, d, C_out), W: (k, C_out)
       returns grad_x (B, d), grad_W (k, C_out), grad_b (C_out)"""
    B, d = x.shape
    k, C_out = W.shape
    pad = k // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    grad_x = np.zeros_like(x, dtype=np.float32)
    grad_W = np.zeros_like(W, dtype=np.float32)
    grad_b = grad_out.sum(axis=(0,1), dtype=np.float32)
    for i in range(d):
        window = x_pad[:, i:i+k]                 # (B, k)
        g = grad_out[:, i, :]                    # (B, C_out)
        grad_W += window.T @ g
        grad_x[:, i] = (g @ W.T).sum(axis=1)     # actually each position contributes to k input positions
        # The above is wrong: each output position i gets gradient from window i:i+k.
        # We need to accumulate into grad_x_pad then crop.
    # Correct backward:
    grad_x_pad = np.zeros((B, d + 2*pad), dtype=np.float32)
    for i in range(d):
        g = grad_out[:, i, :]                    # (B, C_out)
        grad_x_pad[:, i:i+k] += g @ W.T
        grad_W += x_pad[:, i:i+k].T @ g
    grad_x = grad_x_pad[:, pad:pad+d]
    return grad_x, grad_W, grad_b

def softmax_cross_entropy(logits, y):
    """logits: (B, C), y: (B,) int -> loss, grad_logits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return loss, grad.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2

    # z-score per byte
    Xz, mu, sd = zscore_per_byte(X)

    # split: last 20% for validation
    n = Xz.shape[0]
    n_val = int(n * VAL_FRAC)
    n_tr = n - n_val
    idx = np.arange(n)
    X_tr, y_tr = Xz[:n_tr], y[:n_tr]
    X_val, y_val = Xz[n_tr:], y[n_tr:]

    # init weights
    rng = np.random.default_rng(SEED)
    W_conv = (rng.uniform(-1, 1, (KERNEL_SIZE, N_FILTERS)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_dense = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        h = conv1d_forward(Xb, W_conv, b_conv)
        h = np.maximum(h, 0)
        h_pool = h.mean(axis=1)
        logits = h_pool @ W_dense + b_dense
        return logits, h, h_pool

    def backward(Xb, h, h_pool, grad_logits):
        # dense
        grad_W_dense = h_pool.T @ grad_logits + L2 * W_dense
        grad_b_dense = grad_logits.sum(axis=0)
        grad_h_pool = grad_logits @ W_dense.T
        # pool
        B, d, C_out = h.shape
        grad_h = np.broadcast_to(grad_h_pool[:, None, :] / d, (B, d, C_out))
        # ReLU
        grad_h[h <= 0] = 0
        # conv
        grad_X, grad_W_conv, grad_b_conv = conv1d_backward(Xb, grad_h, W_conv)
        grad_W_conv += L2 * W_conv
        return grad_X, grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense

    best_val_acc = -1
    best_epoch = 0
    best_params = None
    t = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx_b = order[s:s+BATCH]
            Xb, yb = X_tr[idx_b], y_tr[idx_b]
            logits, h, h_pool = forward(Xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            gX, gWc, gbc, gWd, gbd = backward(Xb, h, h_pool, grad_logits)
            grads = [gWc, gbc, gWd, gbd]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        logits_val, _, _ = forward(X_val)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    print(f"best val acc {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # retrain on full data for best_epoch epochs
    W_conv, b_conv, W_dense, b_dense = best_params
    params = [W_conv, b_conv, W_dense, b_dense]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s+BATCH]
            Xb, yb = Xz[idx_b], y[idx_b]
            logits, h, h_pool = forward(Xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            gX, gWc, gbc, gWd, gbd = backward(Xb, h, h_pool, grad_logits)
            grads = [gWc, gbc, gWd, gbd]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    W_conv, b_conv, W_dense, b_dense = params
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, N_FILTERS, KERNEL_SIZE, C)
    body = (mu.tobytes() + sd.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() + b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (8 filters, kernel 5) + ReLU + global avg pool + linear -> argmax.
 * Weights layout (little-endian):
 *   int32 magic=0x434F4E56, d, n_filters, ksize, n_classes
 *   float mean[d], std[d]
 *   float W_conv[ksize * n_filters]   (row-major: ksize x n_filters)
 *   float b_conv[n_filters]
 *   float W_dense[n_filters * n_classes] (row-major: n_filters x n_classes)
 *   float b_dense[n_classes] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], ksize = hd[3], n_classes = hd[4];
    if (d != 64 || n_filters != 8 || ksize != 5 || n_classes != 2) {
        fprintf(stderr, "unexpected architecture dims\n"); return 3;
    }
    int pad = ksize / 2;
    long expected = 20L + 4L*(2*d + ksize*n_filters + n_filters + n_filters*n_classes + n_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)ksize * n_filters;
    const float *W_dense = b_conv + n_filters;
    const float *b_dense = W_dense + (long)n_filters * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * n_filters * sizeof(float));
    float *pool = malloc(n_filters * sizeof(float));
    float *logits = malloc(n_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];

        /* conv1d (valid on padded) */
        for (int f = 0; f < n_filters; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < ksize; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[kk * n_filters + f];
                }
                conv_out[t * n_filters + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        /* global average pooling */
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * n_filters + f];
            pool[f] = sum / d;
        }

        /* dense */
        for (int c = 0; c < n_classes; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < n_filters; f++) sum += pool[f] * W_dense[f * n_classes + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```