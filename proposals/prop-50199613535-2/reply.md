```hypothesis
Family: label-tcn (tiny 1D CNN with global max pooling). The anomaly task involves local temporal patterns (spikes, frequency changes) that a linear per-position model cannot capture. A small convolutional layer learns shift-invariant detectors for such patterns, and global pooling aggregates them. If dev accuracy does not exceed label-linear by >1%, the added complexity is not justified.
```
```python
import json, struct, sys, math
import numpy as np

SEED = 12345
KERNEL_SIZES = [3, 5, 7]
NUM_FILTERS_LIST = [8, 16, 32]
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 50
VAL_FRAC = 0.2

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def im2col(x, L):
    """x: (B, d) -> (B*(d-L+1), L)"""
    B, d = x.shape
    T = d - L + 1
    strides = x.strides
    return np.lib.stride_tricks.as_strided(x, shape=(B, T, L), strides=(strides[0], strides[1], strides[1])).reshape(B*T, L)

def col2im(col, B, d, L):
    """col: (B*(d-L+1), L) -> (B, d) by summing overlapping gradients"""
    T = d - L + 1
    grad = np.zeros((B, d), dtype=np.float32)
    col_reshaped = col.reshape(B, T, L)
    for i in range(L):
        grad[:, i:i+T] += col_reshaped[:, :, i]
    return grad

def forward(x, W_conv, b_conv, W_lin, b_lin):
    B, d = x.shape
    K, L = W_conv.shape
    T = d - L + 1
    # conv
    x_col = im2col(x, L)                 # (B*T, L)
    conv = x_col @ W_conv.T + b_conv     # (B*T, K)
    relu = np.maximum(conv, 0)
    relu = relu.reshape(B, T, K)
    # global max pooling
    pool = relu.max(axis=1)              # (B, K)
    # linear
    logits = pool @ W_lin + b_lin        # (B, C)
    return logits, pool, relu, x_col

def loss_and_grad(logits, y, pool, relu, x_col, W_conv, W_lin, L2):
    B = logits.shape[0]
    C = logits.shape[1]
    # softmax cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    d_logits = probs / B
    # linear grads
    d_W_lin = pool.T @ d_logits + L2 * W_lin
    d_b_lin = d_logits.sum(axis=0)
    d_pool = d_logits @ W_lin.T          # (B, K)
    # relu grad
    d_relu = d_pool[:, None, :] * (relu > 0)   # (B, T, K)
    d_relu_flat = d_relu.reshape(B * (relu.shape[1]), -1)
    # conv grads
    d_b_conv = d_relu_flat.sum(axis=0)
    d_W_conv = x_col.T @ d_relu_flat + L2 * W_conv
    # input grad (not needed for last layer)
    return d_W_conv, d_b_conv, d_W_lin, d_b_lin

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, K, L, epochs, rng):
    n, d = X.shape
    C = 2
    # init
    W_conv = rng.normal(0, np.sqrt(2.0 / L), size=(K, L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin = rng.normal(0, np.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = perm[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool, relu, x_col = forward(xb, W_conv, b_conv, W_lin, b_lin)
            d_W_conv, d_b_conv, d_W_lin, d_b_lin = loss_and_grad(logits, yb, pool, relu, x_col, W_conv, W_lin, L2)
            grads = [d_W_conv, d_b_conv, d_W_lin, d_b_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return params

def evaluate(X, y, params):
    logits, _, _, _ = forward(X, *params)
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    val_size = int(n * VAL_FRAC)
    train_size = n - val_size
    # split
    X_tr_full = X_bytes[:train_size]
    y_tr_full = y[:train_size]
    X_val = X_bytes[train_size:]
    y_val = y[train_size:]
    # normalize on training split
    X_tr_f = X_tr_full.astype(np.float32)
    mean = X_tr_f.mean(axis=0)
    std = X_tr_f.std(axis=0)
    std[std == 0] = 1.0
    X_tr_norm = (X_tr_f - mean) / std
    X_val_norm = (X_val.astype(np.float32) - mean) / std

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_K, best_L = None, None
    # grid search
    for K in NUM_FILTERS_LIST:
        for L in KERNEL_SIZES:
            if L > d:
                continue
            # train on training split
            params = train_model(X_tr_norm, y_tr_full, K, L, MAX_EPOCHS, rng)
            # evaluate on validation
            acc = evaluate(X_val_norm, y_val, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_K, best_L = K, L
    print(f"Best val acc: {best_acc:.4f} K={best_K} L={best_L}", file=sys.stderr)

    # retrain on full dataset
    X_full_f = X_bytes.astype(np.float32)
    mean_full = X_full_f.mean(axis=0)
    std_full = X_full_f.std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full_norm = (X_full_f - mean_full) / std_full
    final_params = train_model(X_full_norm, y, best_K, best_L, MAX_EPOCHS, rng)
    W_conv, b_conv, W_lin, b_lin = final_params

    # save weights
    magic = 0x54434E31  # 'TCN1'
    out = struct.pack("<5i", magic, d, best_K, best_L, C)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int T = d - L + 1;
    size_t expected = 20 + (size_t)d*4*2 + (size_t)K*L*4 + (size_t)K*4 + (size_t)K*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W_conv = ptr; ptr += K * L;
    float *b_conv = ptr; ptr += K;
    float *W_lin = ptr; ptr += K * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((size_t)T * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];
        // conv + ReLU
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int l = 0; l < L; l++) sum += x_norm[t + l] * W_conv[f * L + l];
                conv_out[t * K + f] = sum > 0 ? sum : 0;
            }
        }
        // global max pooling
        for (int f = 0; f < K; f++) {
            float m = conv_out[f];
            for (int t = 1; t < T; t++) if (conv_out[t * K + f] > m) m = conv_out[t * K + f];
            pool[f] = m;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += pool[f] * W_lin[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```