```hypothesis
Family: anocnn (tiny 1D CNN with per-position normalization).  
Why: The anomalies are local (spike), sustained (level shift), or structural (frequency change) patterns in a 64-step quantized sinusoid. A 1D CNN with a few filters of width 5 can detect these motifs better than a linear model, while per-position z-scoring removes the sinusoid's phase-dependent mean/variance. The model has ~130 parameters (16 filters×5 + 16 biases + 16×2 dense + 2 biases) plus 128 normalization constants, so inference is ~5k FLOPs — well under the cost front.  
Failure signal: dev accuracy ≤ label-linear (≈0.96) or instructions/item > 10k.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed architecture
NUM_FILTERS = 16
KERNEL_SIZE = 5
PADDING = KERNEL_SIZE // 2          # 2 -> output length stays 64
SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3]
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
TUNE_FRAC = 0.2                     # last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(x, W, b):        # x: (B, 64), W: (F, K), b: (F,) -> (B, 64, F)
    B, T = x.shape
    F, K = W.shape
    pad = PADDING
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((B, T, F), dtype=np.float32)
    for f in range(F):
        for t in range(T):
            out[:, t, f] = (x_pad[:, t:t+K] * W[f]).sum(axis=1) + b[f]
    return out

def relu(x):
    return np.maximum(x, 0)

def gap_forward(x):                 # x: (B, T, F) -> (B, F)
    return x.mean(axis=1)

def dense_forward(x, W, b):         # x: (B, F), W: (F, C), b: (C,) -> (B, C)
    return x @ W + b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def adam_step(params, grads, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
        m_hat = m[i] / (1 - beta1 ** t)
        v_hat = v[i] / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(model, X, y):
    logits = forward(model, X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def forward(model, X):
    x = normalize(X, model['mean'], model['std'])
    x = conv1d_forward(x, model['W_conv'], model['b_conv'])
    x = relu(x)
    x = gap_forward(x)
    x = dense_forward(x, model['W_dense'], model['b_dense'])
    return x

def train_model(X_tr, y_tr, X_va, y_va, lr, l2, rng):
    n, T = X_tr.shape
    F, K, C = NUM_FILTERS, KERNEL_SIZE, 2
    # init
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_dense = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best_acc = -1
    best_params = None
    best_epoch = 0
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X_tr[idx], y_tr[idx]
            # forward
            x_n = normalize(x, model['mean'], model['std'])
            conv = conv1d_forward(x_n, W_conv, b_conv)
            conv_relu = relu(conv)
            gap = gap_forward(conv_relu)
            logits = dense_forward(gap, W_dense, b_dense)
            # loss & grad
            loss, grad_logits = softmax_cross_entropy(logits, yy)
            # dense backward
            grad_W_dense = gap.T @ grad_logits + l2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ W_dense.T
            # gap backward
            grad_conv_relu = grad_gap[:, None, :] / T   # (B,1,F) broadcast to (B,T,F)
            # relu backward
            grad_conv = grad_conv_relu * (conv > 0)
            # conv backward
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            x_pad = np.pad(x_n, ((0,0),(PADDING,PADDING)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = (x_pad[:, k:k+T] * grad_conv[:, :, f]).sum(axis=0).mean()
                grad_b_conv[f] = grad_conv[:, :, f].sum()
            grad_W_conv += l2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            t += 1
            adam_step(params, grads, m, v, t, lr)
        # validate
        model_tmp = {'mean': model['mean'], 'std': model['std'],
                     'W_conv': W_conv, 'b_conv': b_conv,
                     'W_dense': W_dense, 'b_dense': b_dense}
        acc = evaluate(model_tmp, X_va, y_va)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    # return best params and epochs used
    return best_params, best_epoch + 1

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    n_total = X.shape[0]
    n_tune = int(n_total * TUNE_FRAC)
    n_train = n_total - n_tune
    X_train, X_tune = X[:n_train], X[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    # per-position normalization stats on train split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    global model
    model = {'mean': mean, 'std': std}

    # hyperparameter search on tune split
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_hp = None
    best_params = None
    best_epochs = 0
    for lr in LR_GRID:
        for l2 in L2_GRID:
            params, epochs = train_model(X_train, y_train, X_tune, y_tune, lr, l2, rng)
            model_tmp = {'mean': mean, 'std': std,
                         'W_conv': params[0], 'b_conv': params[1],
                         'W_dense': params[2], 'b_dense': params[3]}
            acc = evaluate(model_tmp, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_hp = (lr, l2)
                best_params = params
                best_epochs = epochs

    # retrain on full training set with best hp for best_epochs
    lr, l2 = best_hp
    rng = np.random.default_rng(SEED)
    n_full = X.shape[0]
    W_conv, b_conv, W_dense, b_dense = best_params
    m = [np.zeros_like(p) for p in best_params]
    v = [np.zeros_like(p) for p in best_params]
    t = 0
    for epoch in range(best_epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X[idx], y[idx]
            x_n = normalize(x, mean, std)
            conv = conv1d_forward(x_n, W_conv, b_conv)
            conv_relu = relu(conv)
            gap = gap_forward(conv_relu)
            logits = dense_forward(gap, W_dense, b_dense)
            loss, grad_logits = softmax_cross_entropy(logits, yy)
            grad_W_dense = gap.T @ grad_logits + l2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ W_dense.T
            grad_conv_relu = grad_gap[:, None, :] / d
            grad_conv = grad_conv_relu * (conv > 0)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            x_pad = np.pad(x_n, ((0,0),(PADDING,PADDING)), mode='constant')
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_W_conv[f, k] = (x_pad[:, k:k+d] * grad_conv[:, :, f]).sum(axis=0).mean()
                grad_b_conv[f] = grad_conv[:, :, f].sum()
            grad_W_conv += l2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            t += 1
            adam_step([W_conv, b_conv, W_dense, b_dense], grads, m, v, t, lr)

    # write weights.bin
    # magic: 0x414E4F43 ('ANOC'), d, F, K, C
    header = struct.pack("<5i", 0x414E4F43, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() +
            b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;                    // [F][K]
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;                // [F][C]
    const float *b_dense = W_dense + (long)F * C;
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding=2
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float b = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;           // padding=2
                    if (idx >= 0 && idx < d) sum += in_f[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            gap[f] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += gap[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```