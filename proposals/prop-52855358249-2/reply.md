```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear).  
Why: The anomaly types (spike, level shift, frequency change) are local or spectral patterns in a 64-sample sinusoid. A small 1D convolution (8 filters, kernel 3) can detect these patterns translation-invariantly, then global max pooling summarizes the strongest response per filter. This adds only ~200 parameters vs. linear's 64*256 lookup tables, so inference stays fast and memory low.  
Failure signal: If dev accuracy does not exceed label-linear by >0.5% (absolute), the extra complexity is not justified.
```

```python
"""label-conv1d: 1D conv (8 filters, kernel 3, padding 1) + ReLU + global max pool + linear.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Uses last 20% of train.in as validation for hyperparameter selection."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
CONV_OUT = 8
KERNEL = 3
PAD = 1
STRIDE = 1
CLASSES = 2
SEED = 1
BATCH = 64
LR_GRID = [1e-3, 3e-3]
EPOCH_GRID = [50, 100]
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    # X: (n, d) uint8 -> (n, d) float32 normalized
    return ((X.astype(np.float32) - mean) / std).astype(np.float32)

def conv1d_forward(x, W, b):
    # x: (n, d) float32, W: (cout, k), b: (cout,)
    # padding=1, stride=1 -> output length = d
    n, d = x.shape
    cout, k = W.shape
    assert k == KERNEL
    out = np.zeros((n, d, cout), dtype=np.float32)
    # pad x with zeros on both sides
    x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
    for i in range(d):
        window = x_pad[:, i:i+KERNEL]  # (n, k)
        out[:, i, :] = window @ W.T + b  # (n, cout)
    return np.maximum(out, 0)  # ReLU

def global_max_pool(x):
    # x: (n, d, cout) -> (n, cout)
    return np.max(x, axis=1)

def linear_forward(x, W, b):
    # x: (n, cin), W: (cin, cout), b: (cout,)
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):
    # logits: (n, C), y: (n,) int
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_step(X, y, params, opt_state, lr, l2):
    # params: [W_conv, b_conv, W_lin, b_lin]
    W_conv, b_conv, W_lin, b_lin = params
    m_Wc, v_Wc, m_bc, v_bc, m_Wl, v_Wl, m_bl, v_bl = opt_state
    # forward
    h = conv1d_forward(X, W_conv, b_conv)          # (n, d, cout)
    h_pool = global_max_pool(h)                     # (n, cout)
    logits = linear_forward(h_pool, W_lin, b_lin)   # (n, C)
    # loss grad
    g_logits = softmax_cross_entropy_grad(logits, y)  # (n, C)
    # linear grads
    g_W_lin = h_pool.T @ g_logits + l2 * W_lin       # (cout, C)
    g_b_lin = g_logits.sum(axis=0)                   # (C,)
    # pool grad (max pool: pass gradient to max position)
    g_pool = g_logits @ W_lin.T                       # (n, cout)
    g_h = np.zeros_like(h)
    for i in range(h.shape[1]):
        mask = (h[:, i, :] == h_pool[:, :, None])    # (n, cout) bool
        g_h[:, i, :] = g_pool * mask
    # ReLU grad
    g_h = g_h * (h > 0)
    # conv grads
    n, d = X.shape
    X_pad = np.pad(X, ((0,0), (PAD, PAD)), mode='constant')
    g_W_conv = np.zeros_like(W_conv)
    g_b_conv = np.zeros_like(b_conv)
    for i in range(d):
        window = X_pad[:, i:i+KERNEL]                # (n, k)
        g_W_conv += window.T @ g_h[:, i, :]          # (k, cout)
    g_W_conv = g_W_conv.T + l2 * W_conv              # (cout, k)
    g_b_conv = g_h.sum(axis=(0,1))                   # (cout,)
    grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
    # Adam update
    new_params = []
    new_state = []
    for p, gr, m, v in zip(params, grads,
                           [m_Wc, m_bc, m_Wl, m_bl],
                           [v_Wc, v_bc, v_Wl, v_bl]):
        m = 0.9 * m + 0.1 * gr
        v = 0.999 * v + 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** opt_state[-1]) if False else m / (1 - 0.9 ** (opt_state[-1] + 1))
        v_hat = v / (1 - 0.999 ** (opt_state[-1] + 1))
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_state.extend([m, v])
    return new_params, new_state, logits

def evaluate(X, y, params):
    W_conv, b_conv, W_lin, b_lin = params
    h = conv1d_forward(X, W_conv, b_conv)
    h_pool = global_max_pool(h)
    logits = linear_forward(h_pool, W_lin, b_lin)
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # validation split (last 20%)
    n_val = int(n_all * VAL_FRAC)
    n_train = n_all - n_val
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val, y_val = X_all[n_train:], y_all[n_train:]
    # compute normalization on train split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_n = normalize(X_train, mean, std)
    X_val_n = normalize(X_val, mean, std)
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_lr = None
    best_epochs = None
    # hyperparameter search
    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            # init params
            W_conv = (rng.uniform(-1, 1, (CONV_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
            b_conv = np.zeros(CONV_OUT, np.float32)
            W_lin = (rng.uniform(-1, 1, (CONV_OUT, CLASSES)) * math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
            b_lin = np.zeros(CLASSES, np.float32)
            params = [W_conv, b_conv, W_lin, b_lin]
            opt_state = [np.zeros_like(p) for p in params for _ in (0,1)]  # m,v for each
            step = 0
            for ep in range(epochs):
                order = rng.permutation(n_train)
                for s in range(0, n_train, BATCH):
                    idx = order[s:s+BATCH]
                    params, opt_state, _ = train_step(X_train_n[idx], y_train[idx], params, opt_state, lr, 1e-4)
                    step += 1
            acc = evaluate(X_val_n, y_val, params)
            if acc > best_acc:
                best_acc = acc
                best_params = [p.copy() for p in params]
                best_lr = lr
                best_epochs = epochs
    # retrain on all data with best hyperparameters
    mean_all = X_all.mean(axis=0).astype(np.float32)
    std_all = X_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all_n = normalize(X_all, mean_all, std_all)
    W_conv, b_conv, W_lin, b_lin = best_params
    # re-initialize and train on all
    rng = np.random.default_rng(SEED)
    W_conv = (rng.uniform(-1, 1, (CONV_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(CONV_OUT, np.float32)
    W_lin = (rng.uniform(-1, 1, (CONV_OUT, CLASSES)) * math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
    b_lin = np.zeros(CLASSES, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    opt_state = [np.zeros_like(p) for p in params for _ in (0,1)]
    step = 0
    for ep in range(best_epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            params, opt_state, _ = train_step(X_all_n[idx], y_all[idx], params, opt_state, best_lr, 1e-4)
            step += 1
    W_conv, b_conv, W_lin, b_lin = params
    # pack weights.bin
    # magic: 0x434F4E56 ("CONV"), d=64, C=2, cout=8, kernel=3, pad=1
    header = struct.pack("<6i", 0x434F4E56, 64, 2, CONV_OUT, KERNEL, PAD)
    # floats: W_conv (cout, kernel), b_conv (cout), W_lin (cout, C), b_lin (C), mean (d), std (d)
    floats = np.concatenate([
        W_conv.ravel(),
        b_conv,
        W_lin.ravel(),
        b_lin,
        mean_all,
        std_all
    ]).astype(np.float32)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(floats.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434F4E56, d=64, C=2, cout=8, kernel=3, pad=1
 *   float32 W_conv[cout][kernel], b_conv[cout], W_lin[cout][C], b_lin[C], mean[d], std[d]
 */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], cout = hd[3], kernel = hd[4], pad = hd[5];
    if (d != 64 || C != 2 || cout != 8 || kernel != 3 || pad != 1) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    // expected floats: cout*kernel + cout + cout*C + C + d + d = 8*3+8+8*2+2+64+64 = 24+8+16+2+128 = 178
    long expected_floats = (long)cout * kernel + cout + (long)cout * C + C + 2L * d;
    if (nw != 24 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 6);
    const float *W_conv = p; p += cout * kernel;
    const float *b_conv = p; p += cout;
    const float *W_lin = p; p += cout * C;
    const float *b_lin = p; p += C;
    const float *mean = p; p += d;
    const float *std = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // buffers
    float x_norm[64];
    float conv_out[64][8];   // after ReLU
    float pool_out[8];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d with padding=1, stride=1, kernel=3
        // input x_norm[0..63], pad one zero on each side -> indices -1..64
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < cout; c++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = t + kk - pad;  // -1,0,1 for pad=1
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[c * kernel + kk];
                }
                conv_out[t][c] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // global max pooling over time
        for (int c = 0; c < cout; c++) {
            float maxv = conv_out[0][c];
            for (int t = 1; t < d; t++) if (conv_out[t][c] > maxv) maxv = conv_out[t][c];
            pool_out[c] = maxv;
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int u = 0; u < cout; u++) sum += pool_out[u] * W_lin[u * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```