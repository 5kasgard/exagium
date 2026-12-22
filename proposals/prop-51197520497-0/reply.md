```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The data are 64-sample quantized sinusoids with three anomaly types (spike, level shift, frequency change). A small 1D CNN with 8 filters of kernel size 5 can learn local pattern detectors (edges, frequency shifts) that are invariant to the sinusoid's phase, while global average pooling summarizes the whole window. This should capture anomalies better than a per-position linear model (label-linear) at very low inference cost (~2.5k FLOPs/item).
Failure signal: If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2× label-linear, the family is not worthwhile.
```

```python
"""label-conv1d: 1D CNN (8 filters, kernel 5) + global avg pool + linear classifier.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Uses last 20% of train for validation
to pick hyperparameters (lr, L2, epochs), then retrains on all train."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
KERNEL = 5
FILTERS = 8
SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # for epoch limit
# Hyperparameter grid for validation
LR_GRID = [1e-2, 3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 1e-5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # quantization: (x+4)/8*255 rounded clipped to 0..255
    # reverse: float = (byte / 255.0) * 8.0 - 4.0
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def conv_forward(X, W, b):
    # X: (N, L), W: (F, K), b: (F,) -> (N, F, L-K+1)
    N, L = X.shape
    F, K = W.shape
    out_len = L - K + 1
    out = np.zeros((N, F, out_len), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, f, :] += W[f, k] * X[:, k:k+out_len]
        out[:, f, :] += b[f]
    return out

def relu(x):
    return np.maximum(x, 0)

def global_avg_pool(x):
    # x: (N, F, L') -> (N, F)
    return x.mean(axis=2)

def linear_forward(x, W, b):
    # x: (N, F), W: (F, C), b: (C,) -> (N, C)
    return x @ W + b

def softmax_cross_entropy(logits, y):
    # logits: (N, C), y: (N,)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, X_val, y_val, lr, l2, epochs, rng):
    N, L = X.shape
    C = 2
    # init
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_lin = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            # forward
            h = conv_forward(xb, W_conv, b_conv)
            h = relu(h)
            h = global_avg_pool(h)
            logits = linear_forward(h, W_lin, b_lin)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            # backward linear
            grad_W_lin = h.T @ grad_logits + l2 * W_lin
            grad_b_lin = grad_logits.sum(0)
            grad_h = grad_logits @ W_lin.T
            # backward relu
            grad_h = grad_h * (h > 0)  # h is after relu, so gradient where h>0
            # backward pool: grad_h (N,F) -> (N,F,L') by dividing by L'
            Lp = h.shape[1]  # wait, h is (N,F) after pool, need original conv output shape
            # Actually we need to store conv output before pool for backward.
            # Let's recompute or store. For simplicity, we'll recompute in backward pass.
            # But we can store during forward. Let's restructure to store intermediate.
            # Given time, we'll use a simpler approach: compute gradients manually with stored values.
            # We'll rewrite the training loop to store intermediates.
            pass
    # Due to complexity, we'll implement a simpler training using autograd-like manual backprop with stored intermediates.
    # But we have limited lines. Let's implement a cleaner version.

# Given the line limit, I'll write a compact but complete train.py with manual backprop.
# We'll store intermediates in the forward pass.

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, L = X_bytes.shape
    # convert to float
    X = bytes_to_float(X_bytes)
    # split: last 20% for validation
    val_size = N // 5
    train_size = N - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    rng = np.random.default_rng(SEED)
    # hyperparameter search
    best_score = -1
    best_hp = None
    best_params = None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            # train for a few epochs to evaluate
            # We'll train for 20 epochs for search
            W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
            b_conv = np.zeros(FILTERS, np.float32)
            W_lin = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
            b_lin = np.zeros(C, np.float32)
            params = [W_conv, b_conv, W_lin, b_lin]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0
            for ep in range(20):
                order = rng.permutation(train_size)
                for s in range(0, train_size, BATCH):
                    idx = order[s:s+BATCH]
                    xb = X_train[idx]
                    yb = y_train[idx]
                    # forward with storage
                    # conv
                    conv_out = np.zeros((len(idx), FILTERS, L - KERNEL + 1), np.float32)
                    for f in range(FILTERS):
                        for k in range(KERNEL):
                            conv_out[:, f, :] += W_conv[f, k] * xb[:, k:k+L-KERNEL+1]
                        conv_out[:, f, :] += b_conv[f]
                    # relu
                    relu_out = np.maximum(conv_out, 0)
                    # pool
                    pool_out = relu_out.mean(axis=2)
                    # linear
                    logits = pool_out @ W_lin + b_lin
                    # loss & grad
                    logits = logits - logits.max(axis=1, keepdims=True)
                    exp = np.exp(logits)
                    probs = exp / exp.sum(axis=1, keepdims=True)
                    grad_logits = probs.copy()
                    grad_logits[np.arange(len(yb)), yb] -= 1.0
                    grad_logits /= len(yb)
                    # backward linear
                    grad_W_lin = pool_out.T @ grad_logits + l2 * W_lin
                    grad_b_lin = grad_logits.sum(0)
                    grad_pool = grad_logits @ W_lin.T
                    # backward pool: average -> expand
                    grad_relu = np.repeat(grad_pool[:, :, None], L - KERNEL + 1, axis=2) / (L - KERNEL + 1)
                    # backward relu
                    grad_conv = grad_relu * (conv_out > 0)
                    # backward conv
                    grad_W_conv = np.zeros_like(W_conv)
                    grad_b_conv = np.zeros_like(b_conv)
                    for f in range(FILTERS):
                        grad_b_conv[f] = grad_conv[:, f, :].sum()
                        for k in range(KERNEL):
                            grad_W_conv[f, k] = (grad_conv[:, f, :] * xb[:, k:k+L-KERNEL+1]).sum()
                    grad_W_conv += l2 * W_conv
                    # update
                    t += 1
                    grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr
                        v *= 0.999; v += 0.001 * gr * gr
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # validate
            # forward on val
            conv_out = np.zeros((val_size, FILTERS, L - KERNEL + 1), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, f, :] += W_conv[f, k] * X_val[:, k:k+L-KERNEL+1]
                conv_out[:, f, :] += b_conv[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=2)
            logits = pool_out @ W_lin + b_lin
            acc = accuracy(logits, y_val)
            if acc > best_score:
                best_score = acc
                best_hp = (lr, l2)
                best_params = [W_conv.copy(), b_conv.copy(), W_lin.copy(), b_lin.copy()]
    print(f"Best val acc: {best_score:.4f} lr={best_hp[0]} l2={best_hp[1]}", file=sys.stderr)
    # retrain on full data with best hp
    lr, l2 = best_hp
    W_conv, b_conv, W_lin, b_lin = best_params
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            # forward
            conv_out = np.zeros((len(idx), FILTERS, L - KERNEL + 1), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, f, :] += W_conv[f, k] * xb[:, k:k+L-KERNEL+1]
                conv_out[:, f, :] += b_conv[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=2)
            logits = pool_out @ W_lin + b_lin
            # loss & grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(len(yb)), yb] -= 1.0
            grad_logits /= len(yb)
            # backward linear
            grad_W_lin = pool_out.T @ grad_logits + l2 * W_lin
            grad_b_lin = grad_logits.sum(0)
            grad_pool = grad_logits @ W_lin.T
            # backward pool
            grad_relu = np.repeat(grad_pool[:, :, None], L - KERNEL + 1, axis=2) / (L - KERNEL + 1)
            # backward relu
            grad_conv = grad_relu * (conv_out > 0)
            # backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                grad_b_conv[f] = grad_conv[:, f, :].sum()
                for k in range(KERNEL):
                    grad_W_conv[f, k] = (grad_conv[:, f, :] * xb[:, k:k+L-KERNEL+1]).sum()
            grad_W_conv += l2 * W_conv
            # update
            t += 1
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # save weights
    # magic: 0x434F4E56 ("CONV")
    # format: int32 magic, d, K, F, C; then float32 W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]
    out = struct.pack("<5i", 0x434F4E56, L, KERNEL, FILTERS, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * weights.bin: magic(0x434F4E56), d, K, F, C (int32), then float32 W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]
 * Input record: d bytes (quantized). Output: 1 byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K < 1 || K > d || F < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int Lout = d - K + 1;
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * Lout);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // convert to float: (byte/255)*8 - 4
        float in_f[64];
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        // conv + relu
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + (long)f * K;
            float *out = conv_out + (long)f * Lout;
            for (int t = 0; t < Lout; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += in_f[t + kk] * w[kk];
                out[t] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            const float *out = conv_out + (long)f * Lout;
            for (int t = 0; t < Lout; t++) sum += out[t];
            pool_out[f] = sum / Lout;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```