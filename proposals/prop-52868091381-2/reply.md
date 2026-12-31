```hypothesis
Family: label-conv1d. A tiny 1D CNN with a few filters (4–16), kernel size 3–7, ReLU, global average pooling, and a 2-class linear head. Anomalies (spikes, level shifts, frequency changes) create local temporal patterns that per-position linear models miss; convolutions capture these efficiently. The model adds minimal parameters and inference cost (a few hundred FLOPs per window). If dev accuracy does not exceed label-linear by ≥0.5 pp, the extra complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {'num_filters': 4, 'kernel_size': 3},
    {'num_filters': 4, 'kernel_size': 5},
    {'num_filters': 4, 'kernel_size': 7},
    {'num_filters': 8, 'kernel_size': 3},
    {'num_filters': 8, 'kernel_size': 5},
    {'num_filters': 8, 'kernel_size': 7},
    {'num_filters': 16, 'kernel_size': 3},
    {'num_filters': 16, 'kernel_size': 5},
    {'num_filters': 16, 'kernel_size': 7},
]

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS_SEARCH = 20
EPOCHS_FULL = 50

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(x, W, b, kernel_size):
    # x: (batch, d), W: (num_filters, kernel_size), b: (num_filters,)
    pad = (kernel_size - 1) // 2
    x_pad = np.pad(x, ((0,0), (pad, kernel_size-1-pad)), mode='constant')
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(x_pad, kernel_size, axis=1)  # (batch, d, kernel_size)
    out = np.einsum('bdk,fk->bdf', windows, W) + b  # (batch, d, num_filters)
    return out

def conv1d_backward(dout, x, W, kernel_size):
    # dout: (batch, d, num_filters), x: (batch, d)
    pad = (kernel_size - 1) // 2
    x_pad = np.pad(x, ((0,0), (pad, kernel_size-1-pad)), mode='constant')
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(x_pad, kernel_size, axis=1)  # (batch, d, kernel_size)
    dW = np.einsum('bdf,bdk->fk', dout, windows)
    db = dout.sum(axis=(0,1))
    # dx via full convolution with flipped kernels
    batch, d, _ = dout.shape
    dx_pad = np.zeros((batch, d + 2*pad), dtype=np.float32)
    W_flipped = W[:, ::-1]
    for i in range(d):
        dx_pad[:, i:i+kernel_size] += np.einsum('bf,fk->bk', dout[:, i], W_flipped)
    dx = dx_pad[:, pad:pad+d]
    return dW, db, dx

def train_model(X, y, mean, std, num_filters, kernel_size, epochs, seed, batch_size):
    n, d = X.shape
    X_norm = normalize(X.astype(np.float32), mean, std)
    rng = np.random.default_rng(seed)
    W_conv = rng.normal(0, math.sqrt(2.0 / kernel_size), (num_filters, kernel_size)).astype(np.float32)
    b_conv = np.zeros(num_filters, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / num_filters), (num_filters, 2)).astype(np.float32)
    b_fc = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            # forward
            conv_out = conv1d_forward(x_batch, W_conv, b_conv, kernel_size)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)
            logits = pooled @ W_fc + b_fc
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits /= len(y_batch)
            # backward
            grad_W_fc = pooled.T @ grad_logits
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc.T
            grad_relu = grad_pooled[:, None, :] / d
            grad_conv = grad_relu * (conv_out > 0)
            dW_conv, db_conv, _ = conv1d_backward(grad_conv, x_batch, W_conv, kernel_size)
            grads = [dW_conv, db_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return params

def evaluate(X, y, mean, std, params, kernel_size):
    W_conv, b_conv, W_fc, b_fc = params
    X_norm = normalize(X.astype(np.float32), mean, std)
    conv_out = conv1d_forward(X_norm, W_conv, b_conv, kernel_size)
    relu_out = np.maximum(conv_out, 0)
    pooled = relu_out.mean(axis=1)
    logits = pooled @ W_fc + b_fc
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    train_in, train_key, weights_out = sys.argv[2], sys.argv[3], sys.argv[4]
    X_all = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n_all = X_all.shape[0]
    split = int(0.8 * n_all)
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]
    mean_train = X_train.mean(axis=0).astype(np.float32)
    std_train = X_train.std(axis=0).astype(np.float32)
    std_train[std_train == 0] = 1.0
    best_acc, best_params, best_cfg = -1, None, None
    for i, cfg in enumerate(GRID):
        params = train_model(X_train, y_train, mean_train, std_train, cfg['num_filters'], cfg['kernel_size'], EPOCHS_SEARCH, SEED + i, BATCH)
        acc = evaluate(X_val, y_val, mean_train, std_train, params, cfg['kernel_size'])
        if acc > best_acc:
            best_acc, best_params, best_cfg = acc, params, cfg
    # retrain on full data
    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    final_params = train_model(X_all, y_all, mean_full, std_full, best_cfg['num_filters'], best_cfg['kernel_size'], EPOCHS_FULL, SEED, BATCH)
    W_conv, b_conv, W_fc, b_fc = final_params
    num_filters, kernel_size = best_cfg['num_filters'], best_cfg['kernel_size']
    d = X_all.shape[1]
    magic = 0x434E5631  # "CNV1"
    out = bytearray()
    out += struct.pack("<5i", magic, d, num_filters, kernel_size, 0)
    out += mean_full.astype('<f4').tobytes()
    out += std_full.astype('<f4').tobytes()
    out += W_conv.astype('<f4').tobytes()
    out += b_conv.astype('<f4').tobytes()
    out += W_fc.astype('<f4').tobytes()
    out += b_fc.astype('<f4').tobytes()
    open(weights_out, "wb").write(out)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3];
    if (d <= 0 || num_filters <= 0 || kernel_size <= 0 || kernel_size > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 4 * 2                  // mean, std
        + (size_t)num_filters * kernel_size * 4 // W_conv
        + (size_t)num_filters * 4             // b_conv
        + (size_t)num_filters * 2 * 4         // W_fc
        + 2 * 4;                              // b_fc
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)num_filters * kernel_size;
    const float *W_fc = b_conv + num_filters;
    const float *b_fc = W_fc + (size_t)num_filters * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *pooled = malloc(num_filters * sizeof(float));
    int pad_left = (kernel_size - 1) / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];
        for (int f = 0; f < num_filters; f++) {
            float sum_relu = 0.0f;
            for (int t = 0; t < d; t++) {
                float val = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t - pad_left + kk;
                    if (idx >= 0 && idx < d)
                        val += x_norm[idx] * W_conv[f * kernel_size + kk];
                }
                if (val > 0) sum_relu += val;
            }
            pooled[f] = sum_relu / d;
        }
        float score0 = b_fc[0], score1 = b_fc[1];
        for (int f = 0; f < num_filters; f++) {
            score0 += pooled[f] * W_fc[f * 2];
            score1 += pooled[f] * W_fc[f * 2 + 1];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```