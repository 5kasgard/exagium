```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A tiny 1D CNN with a few filters can capture these local motifs better than a linear model, while adding only ~30 parameters plus per-position normalization. This should improve dev accuracy over label-linear with minimal inference cost (a few hundred FLOPs per window).
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: per-position z-score -> Conv1D(F=4, K=3, valid) -> ReLU -> GlobalAvgPool -> Linear(2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all 4000.
Weights format: magic 0x434E4E31, int32 d,F,K,C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[2][F], lin_b[2]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed after tuning on the validation split)
SEED = 1
F = 4          # number of filters
K = 3          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # Tuning split: last 20% in file order
    n_val = n_all // 5
    n_train = n_all - n_val
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val, y_val = X_all[n_train:], y_all[n_train:]

    # Normalization statistics computed on training split only
    rng = np.random.default_rng(SEED)
    X_train_f = X_train.astype(np.float64)
    mean = X_train_f.mean(axis=0).astype(np.float32)
    std = X_train_f.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mean) / std).astype(np.float32)

    # Initialize parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(X_norm, training=True):
        """X_norm: (N, d) float32. Returns logits (N, C) and cache for backward."""
        N = X_norm.shape[0]
        # im2col for valid convolution: (N, L, K) where L = d - K + 1
        L = d - K + 1
        X_col = np.lib.stride_tricks.sliding_window_view(X_norm, K, axis=1)  # (N, L, K)
        conv_out = np.einsum('nlk,fk->nlf', X_col, conv_w) + conv_b  # (N, L, F)
        relu_out = np.maximum(conv_out, 0)
        avg = relu_out.mean(axis=1)  # (N, F)
        logits = avg @ lin_w.T + lin_b  # (N, C)
        if training:
            cache = (X_col, conv_out, relu_out, avg)
            return logits, cache
        return logits, None

    def loss_and_grad(logits, y, cache):
        N = logits.shape[0]
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N  # dL/dlogits
        # Linear layer gradients
        avg = cache[3]
        d_lin_w = probs.T @ avg + L2 * lin_w
        d_lin_b = probs.sum(axis=0)
        # Backprop through global average pooling
        d_avg = probs @ lin_w  # (N, F)
        d_relu = d_avg[:, None, :] / L  # (N, 1, F) -> broadcast to (N, L, F)
        # ReLU gradient
        conv_out = cache[1]
        d_relu *= (conv_out > 0).astype(np.float32)
        # Convolution gradients
        X_col = cache[0]  # (N, L, K)
        d_conv_w = np.einsum('nlf,nlk->fk', d_relu, X_col) + L2 * conv_w
        d_conv_b = d_relu.sum(axis=(0, 1))
        return d_conv_w, d_conv_b, d_lin_w, d_lin_b

    def evaluate(X, y):
        Xn = normalize(X)
        logits, _ = forward(Xn, training=False)
        preds = logits.argmax(axis=1)
        return (preds == y).mean()

    # Training on training split with validation monitoring
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            Xbn = normalize(Xb)
            logits, cache = forward(Xbn)
            grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Retrain on all data for best_epoch epochs
    conv_w, conv_b, lin_w, lin_b = best_params
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_all[idx], y_all[idx]
            Xbn = normalize(Xb)
            logits, cache = forward(Xbn)
            grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Recompute normalization on all data for final model? Rule: choose settings on tuning split only.
    # We keep mean/std from training split as they are part of the model settings.
    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.tobytes()
    out += std.tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434E4E31, int32 d,F,K,C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C]. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int L = d - K + 1;  // valid convolution output length

    // Expected weight size: 5*4 + d*4*2 + F*K*4 + F*4 + C*F*4 + C*4
    long expected = 20L + (long)d * 8 + (long)F * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * L * F);
    float *avg = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D valid + ReLU, and accumulate sum for global average
        memset(avg, 0, sizeof(float) * F);
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + (long)f * K;
            float bf = conv_b[f];
            float sum_f = 0.0f;
            for (int j = 0; j < L; j++) {
                float val = bf;
                for (int kk = 0; kk < K; kk++) {
                    val += wf[kk] * x_norm[j + kk];
                }
                if (val > 0.0f) sum_f += val;
            }
            avg[f] = sum_f / L;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            const float *wc = lin_w + (long)c * F;
            float val = lin_b[c];
            for (int f = 0; f < F; f++) val += wc[f] * avg[f];
            logits[c] = val;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```