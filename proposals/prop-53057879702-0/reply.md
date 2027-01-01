```hypothesis
Family: label-cnn1d (tiny 1D CNN with global pooling).
Why: Anomalies are local (spikes, level shifts) or global (frequency changes). A 1D kernel of size 3 captures local irregularities; global average pooling aggregates frequency information. The model has ~50 parameters, so inference is a few hundred FLOPs per item, far cheaper than an MLP with hidden units. Trained with Adam on z-scored bytes, it should exceed linear accuracy on this structured signal task.
Failure signal: If dev accuracy does not beat label-linear (or matches it with higher latency), the anomalies are not better captured by local translation-invariant features than by per-position linear weights.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 2027
BATCH = 64
MAX_EPOCHS_GRID = 30
LR_GRID = [0.001, 0.003, 0.01]
EPOCHS_GRID = [10, 20, 30]
NUM_FILTERS = 8
KERNEL_SIZE = 3
D = 64
C = 2
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / np.where(std == 0, 1.0, std)

def he_init(shape, rng):
    fan_in = shape[1] if len(shape) == 2 else shape[1] * shape[2]
    bound = math.sqrt(6.0 / fan_in)
    return rng.uniform(-bound, bound, shape).astype(np.float32)

def conv1d_forward(x, w, b):  # x: (B, D), w: (F, K), b: (F,) -> (B, F, D)
    B, D = x.shape
    F, K = w.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((B, F, D), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, f, :] += x_pad[:, k:k+D] * w[f, k]
        out[:, f, :] += b[f]
    return np.maximum(out, 0)  # ReLU

def conv1d_backward(x, grad_out, w):  # grad_out: (B, F, D) -> grad_x (B,D), grad_w (F,K), grad_b (F,)
    B, D = x.shape
    F, K = w.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    grad_x = np.zeros((B, D), dtype=np.float32)
    grad_w = np.zeros((F, K), dtype=np.float32)
    grad_b = grad_out.sum(axis=(0,2))
    for f in range(F):
        for k in range(K):
            grad_w[f, k] = np.sum(grad_out[:, f, :] * x_pad[:, k:k+D])
            grad_x[:, :] += grad_out[:, f, :] * w[f, k]
    return grad_x, grad_w, grad_b

def linear_forward(x, w, b):  # x: (B, F), w: (F, C), b: (C,) -> (B, C)
    return x @ w + b

def linear_backward(x, grad_out, w):  # grad_out: (B, C) -> grad_x (B,F), grad_w (F,C), grad_b (C,)
    grad_x = grad_out @ w.T
    grad_w = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_w, grad_b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_one_run(X_train, y_train, X_val, y_val, lr, epochs, rng):
    n_train = X_train.shape[0]
    # init params
    conv_w = he_init((NUM_FILTERS, KERNEL_SIZE), rng)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    lin_w = he_init((NUM_FILTERS, C), rng)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            x = X_train[idx]
            y = y_train[idx]
            # forward
            h = conv1d_forward(x, conv_w, conv_b)  # (B, F, D)
            pool = h.mean(axis=2)                  # (B, F)
            logits = linear_forward(pool, lin_w, lin_b)
            loss, grad_logits = softmax_cross_entropy(logits, y)
            # backward
            grad_pool, grad_lin_w, grad_lin_b = linear_backward(pool, grad_logits, lin_w)
            grad_h = np.zeros_like(h)
            for f in range(NUM_FILTERS):
                grad_h[:, f, :] = grad_pool[:, f:f+1] / D
            grad_h = grad_h * (h > 0)  # ReLU backward
            grad_x, grad_conv_w, grad_conv_b = conv1d_backward(x, grad_h, conv_w)
            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validation
        h_val = conv1d_forward(X_val, conv_w, conv_b)
        pool_val = h_val.mean(axis=2)
        logits_val = linear_forward(pool_val, lin_w, lin_b)
        val_acc = accuracy(logits_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_val_acc, best_params

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X_bytes.shape[1] == D and card["classes"] == C
    N = X_bytes.shape[0]
    val_size = N // 5
    train_idx = np.arange(N - val_size)
    val_idx = np.arange(N - val_size, N)
    # compute mean/std on full training set for final model
    mean_full = X_bytes.mean(axis=0).astype(np.float32)
    std_full = X_bytes.std(axis=0).astype(np.float32)
    # for grid search, compute on train split only
    mean_tr = X_bytes[train_idx].mean(axis=0).astype(np.float32)
    std_tr = X_bytes[train_idx].std(axis=0).astype(np.float32)
    X_tr = normalize(X_bytes[train_idx].astype(np.float32), mean_tr, std_tr)
    y_tr = y[train_idx]
    X_val = normalize(X_bytes[val_idx].astype(np.float32), mean_tr, std_tr)
    y_val = y[val_idx]
    # grid search
    best_score = -1.0
    best_lr = best_ep = None
    best_params_grid = None
    for lr in LR_GRID:
        for ep in EPOCHS_GRID:
            rng = np.random.default_rng(SEED + int(lr*10000) + ep)
            score, params = train_one_run(X_tr, y_tr, X_val, y_val, lr, ep, rng)
            if score > best_score:
                best_score = score
                best_lr, best_ep = lr, ep
                best_params_grid = params
    print(f"Best grid: lr={best_lr}, epochs={best_ep}, val_acc={best_score:.4f}", file=sys.stderr)
    # final training on all data with best hyperparameters
    X_all = normalize(X_bytes.astype(np.float32), mean_full, std_full)
    rng = np.random.default_rng(SEED + 12345)
    _, final_params = train_one_run(X_all, y, X_all, y, best_lr, best_ep, rng)  # no val, just train
    conv_w, conv_b, lin_w, lin_b = final_params
    # write weights
    out = struct.pack("<5I", MAGIC, D, C, NUM_FILTERS, KERNEL_SIZE)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    float *mean = (float *)(wb + 20);
    float *std  = mean + d;
    float *conv_w = std + d;
    float *conv_b = conv_w + F * K;
    float *lin_w  = conv_b + F;
    float *lin_b  = lin_w  + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64], padded[66], pool[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float s = std[j];
            in_buf[j] = (xi[j] - mean[j]) / (s == 0.0f ? 1.0f : s);
        }
        padded[0] = 0.0f;
        memcpy(padded + 1, in_buf, d * sizeof(float));
        padded[d + 1] = 0.0f;
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += padded[t + kk] * conv_w[f * K + kk];
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                sum += relu;
            }
            pool[f] = sum / d;
        }
        for (int c = 0; c < C; c++) {
            logits[c] = lin_b[c];
            for (int f = 0; f < F; f++) logits[c] += pool[f] * lin_w[f * C + c];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```