```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).
Reason: The anomalies (spike, level shift, frequency change) are temporal patterns that a few learned convolutional filters can capture better than per-byte linear model, while staying extremely lightweight (few parameters, fast inference).
Failure: If dev accuracy does not exceed label-linear, or if CPU cost per item is significantly higher.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d (K filters, kernel L, valid) -> ReLU -> global max pool -> linear (2 classes).
Grid search over K in {4,8,16}, L in {3,5,7} on last 20% of train.in, then retrain on all data.
Exported weights: magic 0x434E4E31, d, K, L, C; float32 mean[d], std[d], W_conv[K][L], b_conv[K], W_lin[K][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 16]
L_CHOICES = [3, 5, 7]
TUNE_EPOCHS = 20
FINAL_EPOCHS = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_per_pos(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0, dtype=np.float64)
        std = X.std(axis=0, dtype=np.float64)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def im2col(X, L):
    # X: (n, d) -> (n*(d-L+1), L)
    n, d = X.shape
    out_d = d - L + 1
    cols = np.lib.stride_tricks.as_strided(
        X, shape=(n, out_d, L), strides=(X.strides[0], X.strides[1], X.strides[1])
    ).reshape(-1, L)
    return cols, out_d


class CNN:
    def __init__(self, d, K, L, C, rng):
        self.d, self.K, self.L, self.C = d, K, L, C
        self.W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
        self.b_conv = np.zeros(K, np.float32)
        self.W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
        self.b_lin = np.zeros(C, np.float32)
        self.params = [self.W_conv, self.b_conv, self.W_lin, self.b_lin]
        self.state = [(np.zeros_like(p), np.zeros_like(p)) for p in self.params]

    def forward(self, X, train=True):
        # X: (n, d) normalized float32
        n = X.shape[0]
        cols, out_d = im2col(X, self.L)  # (n*out_d, L)
        conv_out = cols @ self.W_conv.T + self.b_conv  # (n*out_d, K)
        conv_out = conv_out.reshape(n, out_d, self.K)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=1)  # (n, K)
        pool_argmax = relu_out.argmax(axis=1)  # (n, K)
        logits = pool_out @ self.W_lin + self.b_lin  # (n, C)
        if train:
            return logits, (cols, conv_out, relu_out, pool_out, pool_argmax)
        return logits, None

    def loss_grad(self, logits, y):
        # logits: (n, C), y: (n,) int
        n = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        return (probs / n).astype(np.float32)

    def backward(self, grad_logits, cache):
        cols, conv_out, relu_out, pool_out, pool_argmax = cache
        n, out_d, K = conv_out.shape
        # linear grad
        grad_W_lin = pool_out.T @ grad_logits + L2 * self.W_lin
        grad_b_lin = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ self.W_lin.T  # (n, K)
        # max pool grad
        grad_relu = np.zeros_like(relu_out)
        for i in range(n):
            for k in range(K):
                t = pool_argmax[i, k]
                grad_relu[i, t, k] = grad_pool[i, k]
        # ReLU grad
        grad_conv = grad_relu * (conv_out > 0)
        grad_conv = grad_conv.reshape(-1, K)  # (n*out_d, K)
        # conv grad
        grad_W_conv = grad_conv.T @ cols + L2 * self.W_conv
        grad_b_conv = grad_conv.sum(axis=0)
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    def adam_step(self, grads, t):
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            m, v = self.state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict(self, X):
        logits, _ = self.forward(X, train=False)
        return logits.argmax(axis=1)

    def accuracy(self, X, y):
        return (self.predict(X) == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, K, L, epochs, rng):
    d, C = X_tr.shape[1], 2
    model = CNN(d, K, L, C, rng)
    n = X_tr.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = model.forward(xb)
            grad_logits = model.loss_grad(logits, yb)
            grads = model.backward(grad_logits, cache)
            t += 1
            model.adam_step(grads, t)
    return model.accuracy(X_val, y_val), model


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X.shape[0]
    split = int(0.8 * n_total)
    X_tr_full, y_tr_full = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Normalize on full training set (for final training) but for tuning we normalize on train split only
    # We'll do grid search using train split normalization
    X_tr_norm, mean_tr, std_tr = zscore_per_pos(X_tr_full.astype(np.float64))
    X_val_norm, _, _ = zscore_per_pos(X_val.astype(np.float64), mean_tr, std_tr)

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_K, best_L = K_CHOICES[0], L_CHOICES[0]
    for K in K_CHOICES:
        for L in L_CHOICES:
            rng_model = np.random.default_rng(SEED + K * 100 + L * 10)
            acc, _ = train_model(X_tr_norm, y_tr_full, X_val_norm, y_val, K, L, TUNE_EPOCHS, rng_model)
            if acc > best_acc:
                best_acc, best_K, best_L = acc, K, L
            print(f"K={K}, L={L}, val_acc={acc:.4f}")

    # Retrain on all data with best hyperparameters
    X_all_norm, mean_all, std_all = zscore_per_pos(X.astype(np.float64))
    rng_final = np.random.default_rng(SEED + best_K * 100 + best_L * 10)
    _, model = train_model(X_all_norm, y, X_all_norm, y, best_K, best_L, FINAL_EPOCHS, rng_final)

    # Export weights
    W_conv = model.W_conv.astype(np.float32)  # (K, L)
    b_conv = model.b_conv.astype(np.float32)
    W_lin = model.W_lin.astype(np.float32)    # (K, C)
    b_lin = model.b_lin.astype(np.float32)
    mean_all = mean_all.astype(np.float32)
    std_all = std_all.astype(np.float32)

    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, best_K, best_L, C)
    body = (
        mean_all.tobytes() +
        std_all.tobytes() +
        W_conv.tobytes() +
        b_conv.tobytes() +
        W_lin.tobytes() +
        b_lin.tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x434E4E31, int32 d, K, L, C; float32 mean[d], std[d], W_conv[K][L], b_conv[K], W_lin[K][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d <= 0 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += (long)K * L;
    const float *b_conv = ptr; ptr += K;
    const float *W_lin = ptr; ptr += (long)K * C;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - L + 1) * K);
    float *pool_out = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            inorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // convolution + ReLU
        int out_len = d - L + 1;
        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + (long)f * L;
            float bf = b_conv[f];
            float max_val = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float sum = bf;
                for (int l = 0; l < L; l++) {
                    sum += inorm[t + l] * wf[l];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }
        // linear
        float scores[2] = {b_lin[0], b_lin[1]};
        for (int f = 0; f < K; f++) {
            scores[0] += pool_out[f] * W_lin[(long)f * C + 0];
            scores[1] += pool_out[f] * W_lin[(long)f * C + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```