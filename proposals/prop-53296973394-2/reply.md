```hypothesis
Family: label-conv1d (tiny 1D CNN with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear model on independent z-scored samples cannot capture. A 1D convolution with a few filters and kernel size 3–5 can detect these patterns, while global max pooling yields translation invariance and a fixed-size representation for the final linear layer.  
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% (absolute) or inference cost per item exceeds 2× label-linear.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(H filters, kernel K, valid) -> ReLU -> GlobalMaxPool -> Linear(C).
Hyperparameters (H, K) chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights: magic 0x434E5631, d, H, C, K; float32 mean[d], std[d]; conv_w[H][K], conv_b[H]; lin_w[H][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Grid for tuning split
H_CHOICES = [4, 8, 16]
K_CHOICES = [3, 5]
TUNE_FRAC = 0.2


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
    return ((X - mu) / sd).astype(np.float32)


def conv1d_forward(x, w, b):  # x: (N, L), w: (H, K), b: (H) -> (N, L-K+1, H)
    N, L = x.shape
    H, K = w.shape
    L_out = L - K + 1
    out = np.zeros((N, L_out, H), dtype=np.float32)
    for h in range(H):
        for k in range(K):
            out[:, :, h] += x[:, k:k + L_out] * w[h, k]
    out += b
    return out


def relu(x):
    return np.maximum(x, 0)


def global_max_pool(x):  # (N, L, H) -> (N, H)
    return x.max(axis=1)


def linear_forward(x, w, b):  # x: (N, H), w: (H, C), b: (C) -> (N, C)
    return x @ w + b


def softmax_cross_entropy_grad(logits, y):  # logits (N, C), y (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def train_model(X_tr, y_tr, X_va, y_va, H, K, rng, epochs):
    C = 2
    d = X_tr.shape[1]
    # init
    w_conv = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    w_lin = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [w_conv, b_conv, w_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_acc = -1.0
    best_params = None
    n = X_tr.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n)) * steps_per_epoch
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, y = X_tr[idx], y_tr[idx]
            # forward
            z = conv1d_forward(x, w_conv, b_conv)
            h = relu(z)
            p = global_max_pool(h)
            logits = linear_forward(p, w_lin, b_lin)
            # loss grad
            g = softmax_cross_entropy_grad(logits, y)  # (B, C)
            # backward linear
            gw_lin = p.T @ g + L2 * w_lin
            gb_lin = g.sum(axis=0)
            gp = g @ w_lin.T  # (B, H)
            # backward pool: route gradient to max positions
            gh = np.zeros_like(h)
            for i in range(h.shape[0]):
                for j in range(H):
                    max_pos = np.argmax(h[i, :, j])
                    gh[i, max_pos, j] = gp[i, j]
            # backward relu
            gh = gh * (z > 0)
            # backward conv
            gw_conv = np.zeros_like(w_conv)
            gb_conv = np.zeros_like(b_conv)
            B, L_out, _ = gh.shape
            for i in range(B):
                for j in range(L_out):
                    for hh in range(H):
                        gb_conv[hh] += gh[i, j, hh]
                        for k in range(K):
                            gw_conv[hh, k] += x[i, j + k] * gh[i, j, hh]
            gw_conv += L2 * w_conv
            grads = [gw_conv, gb_conv, gw_lin, gb_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # validation accuracy
        z = conv1d_forward(X_va, w_conv, b_conv)
        h = relu(z)
        p = global_max_pool(h)
        logits = linear_forward(p, w_lin, b_lin)
        pred = logits.argmax(axis=1)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
    return best_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    tune_n = int(n * TUNE_FRAC)
    train_n = n - tune_n
    # deterministic split: last 20% for tuning
    X_tr_full, y_tr_full = X[:train_n], y[:train_n]
    X_va, y_va = X[train_n:], y[train_n:]
    # fit z-score on train split only for tuning
    mu_tr, sd_tr = zscore_fit(X_tr_full)
    X_tr_z = zscore_apply(X_tr_full, mu_tr, sd_tr)
    X_va_z = zscore_apply(X_va, mu_tr, sd_tr)
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_H, best_K = H_CHOICES[0], K_CHOICES[0]
    best_params = None
    for H in H_CHOICES:
        for K in K_CHOICES:
            rng_config = np.random.default_rng(SEED + H * 100 + K)
            acc, params = train_model(X_tr_z, y_tr_full, X_va_z, y_va, H, K, rng_config, MAX_EPOCHS)
            if acc > best_acc:
                best_acc = acc
                best_H, best_K = H, K
                best_params = params
    # retrain on full training set with best H, K
    mu_full, sd_full = zscore_fit(X)
    X_full_z = zscore_apply(X, mu_full, sd_full)
    rng_final = np.random.default_rng(SEED + best_H * 100 + best_K)
    _, final_params = train_model(X_full_z, y, X_full_z, y, best_H, best_K, rng_final, MAX_EPOCHS)
    w_conv, b_conv, w_lin, b_lin = final_params
    # pack weights
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, d, best_H, C, best_K)
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += w_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += w_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0/1).
 * Weights format: magic(0x434E5631), d, H, C, K; float32 mean[d], std[d];
 * conv_w[H][K], conv_b[H]; lin_w[H][C], lin_b[C]. All little-endian. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (C != 2 || d != 64 || H <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)d * 2 * 4 + (long)H * K * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)H * K;
    const float *lin_w = conv_b + H;
    const float *lin_b = lin_w + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * H);
    float *pool_out = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score
        for (int j = 0; j < d; j++) buf[j] = (xi[j] - mean[j]) / std[j];
        // conv1d valid
        int L_out = d - K + 1;
        for (int h = 0; h < H; h++) {
            for (int t = 0; t < L_out; t++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < K; kk++) sum += buf[t + kk] * conv_w[h * K + kk];
                conv_out[h * L_out + t] = sum > 0 ? sum : 0; // ReLU fused
            }
        }
        // global max pool
        for (int h = 0; h < H; h++) {
            float mx = conv_out[h * L_out];
            for (int t = 1; t < L_out; t++) {
                float v = conv_out[h * L_out + t];
                if (v > mx) mx = v;
            }
            pool_out[h] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int h = 0; h < H; h++) sum += pool_out[h] * lin_w[h * C + c];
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