```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 5) with global max-pooling and a linear head.
Why it should work: Anomalies are local (spikes, level shifts, frequency changes) – convolution captures them with weight sharing, while max-pooling gives translation invariance. The model has ~1 KB weights and ~2k FLOPs/item, far cheaper than the linear baseline's 16k features.
Failure signal: If dev accuracy ≤ label-linear, the anomalies are purely position-specific (e.g. fixed spike locations) so weight sharing hurts.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid (tuned on last 20% of train.in)
GRID = [
    {"K": 8, "L": 3, "lr": 1e-3, "epochs": 100},
    {"K": 8, "L": 5, "lr": 1e-3, "epochs": 100},
    {"K": 16, "L": 3, "lr": 3e-3, "epochs": 100},
    {"K": 16, "L": 5, "lr": 3e-3, "epochs": 100},
]
BATCH = 64
L2 = 1e-4
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(x, W, b, pad):
    # x: (N, d), W: (K, L), b: (K,) -> (N, K, d)
    N, d = x.shape
    K, L = W.shape
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((N, K, d), np.float32)
    for k in range(K):
        for l in range(L):
            out[:, k, :] += xp[:, l:l+d] * W[k, l]
        out[:, k, :] += b[k]
    return out

def relu(x):
    return np.maximum(x, 0)

def max_pool(x):
    # x: (N, K, d) -> (N, K)
    return x.max(axis=2)

def linear_forward(x, W, b):
    return x @ W + b

def softmax_cross_entropy(logits, y):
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
    return (logits.argmax(1) == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, K, L, lr, epochs, rng):
    d = X_tr.shape[1]
    C = 2
    pad = (L - 1) // 2
    # init
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, y = X_tr[idx], y_tr[idx]
            # forward
            conv = conv1d_forward(x, W_conv, b_conv, pad)
            hid = relu(conv)
            pooled = max_pool(hid)
            logits = linear_forward(pooled, W_fc, b_fc)
            loss, grad_logits = softmax_cross_entropy(logits, y)
            # backward
            # linear
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(0)
            grad_pooled = grad_logits @ W_fc.T
            # max pool: gradient routed to max positions
            grad_hid = np.zeros_like(hid)
            for i in range(hid.shape[0]):
                for k in range(K):
                    max_pos = np.argmax(hid[i, k])
                    grad_hid[i, k, max_pos] = grad_pooled[i, k]
            # relu
            grad_conv = grad_hid * (conv > 0)
            # conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
            for k in range(K):
                for l in range(L):
                    grad_W_conv[k, l] = (grad_conv[:, k, :] * xp[:, l:l+d]).sum(0)
                grad_b_conv[k] = grad_conv[:, k, :].sum()
            grad_W_conv += L2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    # split for validation (last 20%)
    n = X.shape[0]
    val_size = int(n * VAL_FRAC)
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    # compute mean/std on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_tr_n = normalize(X_tr.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)
    # grid search
    best_acc = -1
    best_params = None
    best_cfg = None
    for cfg in GRID:
        params = train_model(X_tr_n, y_tr, X_val_n, y_val, **cfg, rng=rng)
        W_conv, b_conv, W_fc, b_fc = params
        pad = (cfg["L"] - 1) // 2
        conv = conv1d_forward(X_val_n, W_conv, b_conv, pad)
        hid = relu(conv)
        pooled = max_pool(hid)
        logits = linear_forward(pooled, W_fc, b_fc)
        acc = accuracy(logits, y_val)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_cfg = cfg
    # retrain on full data with best config
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_n = normalize(X.astype(np.float32), mean_full, std_full)
    final_params = train_model(X_full_n, y, X_full_n, y, **best_cfg, rng=rng)
    W_conv, b_conv, W_fc, b_fc = final_params
    K, L = best_cfg["K"], best_cfg["L"]
    # write weights
    magic = 0x434E4E31  # 'CNN1'
    # layout: magic, d, K, L, C, mean[d], std[d], W_conv[K][L], b_conv[K], W_fc[K][C], b_fc[C]
    header = struct.pack("<5i", magic, d, K, L, C)
    body = (mean_full.tobytes() + std_full.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int pad = (L - 1) / 2;
    long expected = 20 + 4L * (2L * d + K * L + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *W_conv = std + d;
    float *b_conv = W_conv + K * L;
    float *W_fc = b_conv + K;
    float *b_fc = W_fc + K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(K * d * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d with same padding (zero pad)
        for (int f = 0; f < K; f++) {
            const float *w = W_conv + f * L;
            float bias = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int l = 0; l < L; l++) {
                    int idx = t + l - pad;
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[l];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0; // ReLU fused
            }
        }
        // global max pooling
        for (int f = 0; f < K; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * W_fc[f * C + c];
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