```hypothesis
The anomaly windows are 64-sample quantized sinusoids; 10% contain a localized spike, level shift, or frequency change. A linear model (label-linear) only sees per-position statistics and misses temporal patterns. A tiny 1D convolution (8 filters, kernel 8) with global max pooling can detect such local deviations while adding only ~500 multiply-adds per item. If dev accuracy does not exceed label-linear by ≥0.5 pp, the extra complexity is not justified.
```
```python
"""label-conv1d: 1D convolution + global max pooling + linear classifier for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x434E5631, d, K, L, C; float32 mean[d], std[d], conv_w[K][L], conv_b[K], lin_w[K][C], lin_b[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split (last 20% of train)
GRID_K = [4, 8, 16]
GRID_L = [4, 8, 16]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window(x, L):
    """x: (n, d) -> (n, d-L+1, L) view"""
    n, d = x.shape
    assert L <= d
    shape = (n, d - L + 1, L)
    strides = (x.strides[0], x.strides[1], x.strides[1])
    return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)

def train_model(X, y, K, L, C, rng, epochs, verbose=False):
    n, d = X.shape
    # per-feature normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)

    # init weights
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin  = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]          # (b, d)
            yb = y[idx]           # (b,)

            # forward
            xw = sliding_window(xb, L)           # (b, T, L)  T = d-L+1
            conv = np.einsum('btl,kl->btk', xw, W_conv) + b_conv  # (b, T, K)
            conv_relu = np.maximum(conv, 0)
            # max pooling, keep argmax for backward
            pooled = np.max(conv_relu, axis=1)   # (b, K)
            argmax_t = np.argmax(conv_relu, axis=1)  # (b, K)
            scores = pooled @ W_lin + b_lin       # (b, C)
            # softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            d_scores = probs / len(yb)            # (b, C)

            # backward linear
            d_W_lin = pooled.T @ d_scores + L2 * W_lin
            d_b_lin = d_scores.sum(axis=0)
            d_pooled = d_scores @ W_lin.T          # (b, K)

            # backward max pooling + ReLU
            d_conv = np.zeros_like(conv)
            for i in range(len(yb)):
                for k in range(K):
                    t_max = argmax_t[i, k]
                    if conv_relu[i, t_max, k] > 0:
                        d_conv[i, t_max, k] = d_pooled[i, k]

            # backward convolution
            d_W_conv = np.einsum('btk,btl->kl', d_conv, xw) + L2 * W_conv
            d_b_conv = d_conv.sum(axis=(0,1))
            d_xw = np.einsum('btk,kl->btl', d_conv, W_conv)   # (b, T, L)

            # accumulate d_xw to d_Xn (overlapping windows)
            d_Xn = np.zeros_like(xb)
            for t_pos in range(d - L + 1):
                d_Xn[:, t_pos:t_pos+L] += d_xw[:, t_pos, :]

            grads = [d_W_conv, d_b_conv, d_W_lin, d_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return mean, std, params[0], params[1], params[2], params[3]

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = n - n // 5
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1
    best_cfg = None
    best_weights = None
    rng_base = np.random.default_rng(SEED)

    for K in GRID_K:
        for L in GRID_L:
            if L > d: continue
            rng = np.random.default_rng(rng_base.integers(2**32))
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
            mean, std, W_conv, b_conv, W_lin, b_lin = train_model(X_train, y_train, K, L, C, rng, epochs)
            # evaluate on tune
            Xn_tune = ((X_tune - mean) / std).astype(np.float32)
            xw = sliding_window(Xn_tune, L)
            conv = np.einsum('btl,kl->btk', xw, W_conv) + b_conv
            conv_relu = np.maximum(conv, 0)
            pooled = np.max(conv_relu, axis=1)
            scores = pooled @ W_lin + b_lin
            preds = scores.argmax(axis=1)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_cfg = (K, L)
                best_weights = (mean, std, W_conv, b_conv, W_lin, b_lin)
            print(f"  K={K} L={L} tune_acc={acc:.4f}")

    K, L = best_cfg
    print(f"Best: K={K} L={L} acc={best_acc:.4f}, retraining on all data...")
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    mean, std, W_conv, b_conv, W_lin, b_lin = train_model(X, y, K, L, C, rng, epochs)

    # pack weights
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<5i", magic, d, K, L, C)
    blob = header
    blob += mean.astype("<f4").tobytes()
    blob += std.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d <= 0 || K <= 0 || L <= 0 || C <= 0 || C > 256 || L > d) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin  = b_conv + K;
    const float *b_lin  = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - L + 1) * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        int T = d - L + 1;
        for (int fi = 0; fi < K; fi++) {
            float maxv = -INFINITY;
            for (int t = 0; t < T; t++) {
                float sum = b_conv[fi];
                for (int l = 0; l < L; l++) {
                    sum += xn[t + l] * W_conv[fi * L + l];
                }
                if (sum > 0) {
                    if (sum > maxv) maxv = sum;
                }
            }
            pooled[fi] = (maxv == -INFINITY) ? 0.0f : maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int fi = 0; fi < K; fi++) {
                sum += pooled[fi] * W_lin[fi * C + c];
            }
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pooled); free(scores);
    if (x) free(x);
    free(wbuf);
    return 0;
}
```