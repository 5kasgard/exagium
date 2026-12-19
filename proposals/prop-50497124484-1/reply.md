```hypothesis
Family: label-tinycnn. A 1D CNN with 16 filters (kernel 5), ReLU, global average pooling, and a linear head. It captures local temporal patterns (spikes, frequency shifts) that a linear model misses. If dev accuracy does not exceed label-linear by ≥0.5% or inference cost exceeds 2× label-linear, the hypothesis fails.
```

```python
"""label-tinycnn: tiny 1D CNN for anomaly detection.
train.py card.json train.in train.key weights.bin
Architecture: per-byte z-score -> Conv1D(1->16, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(16->2).
Training: Adam, cross-entropy, early stopping on last 20% of train.in, then retrain on all data.
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[C][F], b_lin[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS = 3e-3, 0.9, 0.999, 1e-8
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 5
VAL_FRAC = 0.2

F = 16          # number of filters
K = 5           # kernel size
PAD = K // 2    # same padding

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, pad):   # x: (B, L, 1) -> (B*L, kernel)
    B, L, _ = x.shape
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (kernel,1), axis=(1,2))  # (B, L, kernel, 1)
    return cols.reshape(B*L, kernel)

def col2im(cols, B, L, kernel, pad):   # cols: (B*L, kernel) -> (B, L+2*pad, 1)
    x_pad = np.zeros((B, L + 2*pad, 1), dtype=np.float32)
    cols_reshaped = cols.reshape(B, L, kernel, 1)
    for k in range(kernel):
        x_pad[:, k:k+L, 0] += cols_reshaped[:, :, k, 0]
    return x_pad

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]; C = card["classes"]
    n = X_bytes.shape[0]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # split
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X_bytes[train_idx], y[train_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    # per-byte normalization on training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd)[:, :, None]   # (N, d, 1)

    X_tr_n = normalize(X_tr)
    X_val_n = normalize(X_val)

    # initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)  # (F, K)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32)  # (C, F)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X, training=True):
        # X: (B, d, 1)
        B = X.shape[0]
        # conv
        cols = im2col(X, K, PAD)                 # (B*d, K)
        conv_out = cols @ W_conv.T + b_conv      # (B*d, F)
        conv_out = conv_out.reshape(B, d, F)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # global average pooling
        pooled = relu_out.mean(axis=1)           # (B, F)
        # linear
        scores = pooled @ W_lin.T + b_lin        # (B, C)
        return scores, pooled, relu_out, conv_out, cols

    def loss_and_grad(scores, y):
        # softmax cross-entropy
        B = scores.shape[0]
        scores_max = scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
        grad_scores = probs.copy()
        grad_scores[np.arange(B), y] -= 1.0
        grad_scores /= B
        return loss, grad_scores

    def backward(grad_scores, pooled, relu_out, conv_out, cols, X):
        B = X.shape[0]
        # linear grads
        grad_W_lin = grad_scores.T @ pooled + L2 * W_lin
        grad_b_lin = grad_scores.sum(axis=0)
        grad_pooled = grad_scores @ W_lin
        # pooling grad
        grad_relu = grad_pooled[:, None, :] / d   # (B, 1, F) -> broadcast to (B, d, F)
        # ReLU grad
        grad_conv = grad_relu * (conv_out > 0)
        # conv grad
        grad_conv_flat = grad_conv.reshape(B*d, F)
        grad_W_conv = grad_conv_flat.T @ cols + L2 * W_conv
        grad_b_conv = grad_conv_flat.sum(axis=0)
        # no need to backprop to input
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    def evaluate(X, y):
        scores, _, _, _, _ = forward(X, training=False)
        preds = scores.argmax(axis=1)
        return (preds == y).mean()

    # training on train split with validation
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_tr_n))
        for s in range(0, len(X_tr_n), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr_n[idx], y_tr[idx]
            scores, pooled, relu_out, conv_out, cols = forward(Xb)
            loss, grad_scores = loss_and_grad(scores, yb)
            grads = backward(grad_scores, pooled, relu_out, conv_out, cols, Xb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)
        val_acc = evaluate(X_val_n, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch >= PATIENCE:
            break

    # retrain on all data for best_epoch+1 epochs
    X_all_n = normalize(X_bytes)
    params = [p.copy() for p in best_params]  # start from best
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_all_n[idx], y[idx]
            scores, pooled, relu_out, conv_out, cols = forward(Xb)
            loss, grad_scores = loss_and_grad(scores, yb)
            grads = backward(grad_scores, pooled, relu_out, conv_out, cols, Xb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    W_conv, b_conv, W_lin, b_lin = params

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, d, F, K, C)
    out = hdr
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + F*K + F + C*F + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding=2 (same)
        // input length 64, kernel 5, pad 2 -> output 64
        // we compute for each output position t (0..63) and filter f (0..15)
        // conv_out[t*F + f] = b_conv[f] + sum_{k=0..4} norm[t + k - 2] * W_conv[f*5 + k] (with zero padding)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;
                    if (idx >= 0 && idx < d) sum += norm[idx] * W_conv[f * K + kk];
                }
                conv_out[t * F + f] = sum;
            }
        }

        // ReLU and global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                sum += (v > 0.0f) ? v : 0.0f;
            }
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[c * F + f];
            scores[c] = sum;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```