```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear). Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that 1D convolutions capture better than per-byte linear models. A tiny CNN (8 filters, kernel 5) on per-position normalized inputs adds minimal compute (~2k FLOPs/item) but should significantly improve accuracy over label-linear. If dev accuracy does not exceed label-linear by >1%, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

GRID = {
    'num_filters': [4, 8],
    'kernel_size': [3, 5],
    'lr': [1e-3, 3e-3],
}
SEED = 1
BATCH = 64
EPOCHS_TUNE = 10
EPOCHS_FULL = 20
L2 = 1e-4
VAL_FRAC = 0.2

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(X, W, b):
    n, d = X.shape
    f, k = W.shape
    out_len = d - k + 1
    out = np.zeros((n, f, out_len), dtype=np.float32)
    for i in range(out_len):
        out[:, :, i] = X[:, i:i+k] @ W.T + b
    return out

def global_avg_pool(x):
    return x.mean(axis=2)

def linear_forward(x, W, b):
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):
    n = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def train_model(X_train, y_train, X_val, y_val, config, rng, epochs):
    d = X_train.shape[1]
    f = config['num_filters']
    k = config['kernel_size']
    C = 2
    W_conv = rng.normal(0, math.sqrt(2.0 / k), (f, k)).astype(np.float32)
    b_conv = np.zeros(f, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / f), (f, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_train.shape[0]
    best_val_acc = 0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_train[idx]
            y = y_train[idx]
            conv_out = conv1d_forward(x, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pooled = global_avg_pool(relu_out)
            logits = linear_forward(pooled, W_fc, b_fc)
            grad_logits = softmax_cross_entropy_grad(logits, y)
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc.T
            grad_relu = grad_pooled[:, :, None] * (conv_out > 0)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            b, f_, L = grad_relu.shape
            for i in range(L):
                grad_W_conv += x[:, i:i+k].T @ grad_relu[:, :, i]
                grad_b_conv += grad_relu[:, :, i].sum(axis=0)
            grad_W_conv = grad_W_conv.T + L2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= config['lr'] * m_hat / (np.sqrt(v_hat) + 1e-8)
        conv_out = conv1d_forward(X_val, W_conv, b_conv)
        relu_out = np.maximum(conv_out, 0)
        pooled = global_avg_pool(relu_out)
        logits = linear_forward(pooled, W_fc, b_fc)
        preds = logits.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n_total = X_bytes.shape[0]
    val_size = int(n_total * VAL_FRAC)
    train_size = n_total - val_size
    X_train_bytes = X_bytes[:train_size]
    y_train = y[:train_size]
    X_val_bytes = X_bytes[train_size:]
    y_val = y[train_size:]
    mean = X_train_bytes.mean(axis=0).astype(np.float32)
    std = X_train_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train = normalize(X_train_bytes.astype(np.float32), mean, std)
    X_val = normalize(X_val_bytes.astype(np.float32), mean, std)
    rng = np.random.default_rng(SEED)
    best_config = None
    best_acc = -1
    best_params = None
    for nf in GRID['num_filters']:
        for ks in GRID['kernel_size']:
            for lr in GRID['lr']:
                config = {'num_filters': nf, 'kernel_size': ks, 'lr': lr}
                config_rng = np.random.default_rng(SEED + nf*100 + ks*10 + int(lr*10000))
                params, acc = train_model(X_train, y_train, X_val, y_val, config, config_rng, EPOCHS_TUNE)
                if acc > best_acc:
                    best_acc = acc
                    best_config = config
                    best_params = params
    print(f"Best config: {best_config}, val acc: {best_acc:.4f}", file=sys.stderr)
    mean_full = X_bytes.mean(axis=0).astype(np.float32)
    std_full = X_bytes.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full = normalize(X_bytes.astype(np.float32), mean_full, std_full)
    full_rng = np.random.default_rng(SEED + 9999)
    final_params, _ = train_model(X_full, y, X_full, y, best_config, full_rng, EPOCHS_FULL)
    W_conv, b_conv, W_fc, b_fc = final_params
    magic = 0x434F4E31
    header = struct.pack("<5i", magic, d, best_config['num_filters'], best_config['kernel_size'], C)
    body = mean_full.astype("<f4").tobytes() + std_full.astype("<f4").tobytes()
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_fc.astype("<f4").tobytes()
    body += b_fc.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    unsigned char *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int num_filters = hd[2];
    int kernel_size = hd[3];
    int C = hd[4];
    if (C != 2 || d != 64 || num_filters <= 0 || kernel_size <= 0) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)num_filters * kernel_size * 4 + (long)num_filters * 4 + (long)num_filters * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_w = ptr; ptr += (long)num_filters * kernel_size;
    float *conv_b = ptr; ptr += num_filters;
    float *fc_w = ptr; ptr += (long)num_filters * C;
    float *fc_b = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    float *norm = (float *)malloc(d * sizeof(float));
    int out_len = d - kernel_size + 1;
    float *conv_out = (float *)malloc((long)num_filters * out_len * sizeof(float));
    float *pooled = (float *)malloc(num_filters * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int p = 0; p < out_len; p++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    acc += conv_w[f * kernel_size + kk] * norm[p + kk];
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                conv_out[f * out_len + p] = relu;
                sum += relu;
            }
            pooled[f] = sum / out_len;
        }
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < num_filters; f++) {
                acc += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```