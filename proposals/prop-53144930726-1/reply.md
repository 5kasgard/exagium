```hypothesis
Family: anomcnn (1D CNN with per-position normalization).  
Why: Anomalies are local (spike, level shift) or spectral (frequency change). A small 1D CNN (8 filters, kernel 5) with global max pooling can detect local irregularities anywhere in the 64-sample window, while per-position z-scoring removes the non-stationary sinusoid baseline. This should surpass linear models (0.9695) at very low cost (~2500 ops/item).  
Failure: Dev accuracy ≤ 0.9695 or instructions/item > 10000.
```

```python
"""anomcnn: 1D CNN for anomaly detection on 64-sample quantized sinusoids.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, stride=1, valid) -> ReLU
-> GlobalMaxPool -> Linear(2) -> Softmax. Adam lr=1e-3, L2=1e-4, batch=64.
Tunes epoch count on last 20% of train.in, then retrains on all 4000 samples.
Weights format: magic 0x414E4F43, d=64, F=8, K=5, C=2; then float32 arrays:
mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 80
VAL_FRAC = 0.2
F, K, C = 8, 5, 2  # filters, kernel, classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)

def zscore_apply(X, mu, sd):
    return (X - mu) / sd

def conv1d_forward(x, w, b):  # x: (B, L, 1), w: (F, 1, K), b: (F)
    B, L, _ = x.shape
    F, _, K = w.shape
    L_out = L - K + 1
    out = np.zeros((B, L_out, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += x[:, k:k+L_out, 0] * w[f, 0, k]
    out += b
    return out

def relu(x):
    return np.maximum(x, 0)

def global_max_pool(x):  # x: (B, L, F)
    return x.max(axis=1)

def linear_forward(x, w, b):  # x: (B, F), w: (F, C), b: (C)
    return x @ w + b

def softmax_cross_entropy(logits, y):
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return loss, grad.astype(np.float32)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and C == card["classes"]

    rng = np.random.default_rng(SEED)
    # split
    val_size = int(n * VAL_FRAC)
    train_size = n - val_size
    idx = np.arange(n)
    # validation is last 20% by file order
    train_idx, val_idx = idx[:train_size], idx[train_size:]

    X_train, y_train = X_bytes[train_idx], y[train_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    # per-position normalization on training set
    mu, sd = zscore_fit(X_train.astype(np.float64))
    X_train_n = zscore_apply(X_train.astype(np.float32), mu, sd)[:, :, None]  # (n_tr, 64, 1)
    X_val_n = zscore_apply(X_val.astype(np.float32), mu, sd)[:, :, None]

    # init parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, 1, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    param_shapes = [p.shape for p in params]
    param_sizes = [p.size for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X):
        h = conv1d_forward(X, conv_w, conv_b)
        h = relu(h)
        h = global_max_pool(h)
        logits = linear_forward(h, fc_w, fc_b)
        return logits, h

    def backward(X, h, grad_logits):
        # grad_logits: (B, C)
        grad_fc_w = h.T @ grad_logits + L2 * fc_w
        grad_fc_b = grad_logits.sum(axis=0)
        grad_h = grad_logits @ fc_w.T  # (B, F)
        # ReLU mask
        grad_h_pool = np.zeros_like(h)  # (B, F) not used, we need grad before pooling
        # We need to route grad_h back through max pooling
        # Since we only have h after pooling, we must recompute or store indices.
        # For simplicity, we recompute forward with storing max indices.
        pass  # We'll implement a combined forward-backward that stores indices.

    # Instead of separate functions, we'll write a combined training loop that stores max indices.
    # Let's implement a more straightforward but slightly less modular backprop.

    # We'll implement the whole forward/backward in the loop for clarity.
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx_batch = order[s:s+BATCH]
            x = X_train_n[idx_batch]
            yy = y_train[idx_batch]
            B = len(idx_batch)

            # forward
            # conv
            conv_out = np.zeros((B, 64 - K + 1, F), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+64-K+1, 0] * conv_w[f, 0, k]
            conv_out += conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # global max pool with indices
            pool_out = np.zeros((B, F), dtype=np.float32)
            pool_idx = np.zeros((B, F), dtype=np.int32)
            for f in range(F):
                pool_idx[:, f] = relu_out[:, :, f].argmax(axis=1)
                pool_out[np.arange(B), f] = relu_out[np.arange(B), pool_idx[:, f], f]
            # linear
            logits = pool_out @ fc_w + fc_b

            # loss and grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # backward linear
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T  # (B, F)

            # backward max pool
            grad_relu = np.zeros_like(relu_out)
            for f in range(F):
                grad_relu[np.arange(B), pool_idx[:, f], f] = grad_pool[:, f]

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, 0, k] = (x[:, k:k+64-K+1, 0] * grad_conv[:, :, f]).sum() + L2 * conv_w[f, 0, k]

            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        with np.errstate(all='ignore'):
            # forward on val
            B = len(X_val_n)
            conv_out = np.zeros((B, 64 - K + 1, F), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += X_val_n[:, k:k+64-K+1, 0] * conv_w[f, 0, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)
            logits = pool_out @ fc_w + fc_b
            val_acc = accuracy(logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch % 10 == 0:
            print(f"epoch {epoch}: val_acc={val_acc:.4f}, best={best_val_acc:.4f} at {best_epoch}", file=sys.stderr)

    # retrain on all data for best_epoch epochs
    print(f"Retraining on full data for {best_epoch} epochs", file=sys.stderr)
    # re-init with same seed? We'll continue from best_params but reset Adam state.
    conv_w, conv_b, fc_w, fc_b = best_params
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    X_all_n = zscore_apply(X_bytes.astype(np.float32), mu, sd)[:, :, None]
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            x = X_all_n[idx_batch]
            yy = y[idx_batch]
            B = len(idx_batch)

            # forward
            conv_out = np.zeros((B, 64 - K + 1, F), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+64-K+1, 0] * conv_w[f, 0, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)
            logits = pool_out @ fc_w + fc_b

            # loss and grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            # backward linear
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T

            # backward max pool (need indices again)
            pool_idx = relu_out.argmax(axis=1)
            grad_relu = np.zeros_like(relu_out)
            for f in range(F):
                grad_relu[np.arange(B), pool_idx[:, f], f] = grad_pool[:, f]

            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, 0, k] = (x[:, k:k+64-K+1, 0] * grad_conv[:, :, f]).sum() + L2 * conv_w[f, 0, k]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # final validation on all data (just for info)
    conv_out = np.zeros((n, 64 - K + 1, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            conv_out[:, :, f] += X_all_n[:, k:k+64-K+1, 0] * conv_w[f, 0, k]
    conv_out += conv_b
    relu_out = np.maximum(conv_out, 0)
    pool_out = relu_out.max(axis=1)
    logits = pool_out @ fc_w + fc_b
    train_acc = accuracy(logits, y)
    print(f"Final train accuracy: {train_acc:.4f}", file=sys.stderr)

    # save weights
    magic = 0x414E4F43  # "ANOC"
    header = struct.pack("<5i", magic, d, F, K, C)
    # mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* anomcnn inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized samples). Output: 1-byte class (0/1).
 * Weights format: magic 0x414E4F43, d=64, F=8, K=5, C=2; then float32 arrays:
 * mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // expected size: 20 header + 4*(d*2 + F*K + F + F*C + C)
    long expected = 20 + 4L * (d * 2 + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w   = ptr; ptr += F * C;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d valid
        int L_out = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < L_out; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[p + kk] * w[kk];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f]; // p=0
            for (int p = 1; p < L_out; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // linear
        float best_score = -1e30;
        int best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = fc_b[c];
            for (int f = 0; f < F; f++) {
                score += pool_out[f] * fc_w[f * C + c];
            }
            if (score > best_score) {
                best_score = score;
                best_class = c;
            }
        }
        unsigned char out_byte = (unsigned char)best_class;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```