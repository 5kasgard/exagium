```hypothesis
Family: label-cnn1d (1D CNN with global average pooling).
Why: The 64-sample windows are time series where anomalies (spike, level shift, frequency change) create local temporal patterns. A tiny 1D CNN (8 filters of width 5) captures such patterns better than per-position linear models, yet adds only ~66 parameters and ~500 FLOPs/item.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% absolute, the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d(K=8,F=5) -> ReLU -> global avg pool -> linear(2).
Trains on 80% of train.in, validates on last 20% to pick epoch count, then retrains on all data.
Weights format (little-endian):
  magic=0x434E4E31, d, K, F, C
  float32 mean[d], std[d]
  float32 filters[K*F], filter_bias[K]
  float32 linear_w[K*C], linear_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
K, F = 8, 5          # 8 filters, width 5
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Split: first 80% train, last 20% tune (file order)
    n = X.shape[0]
    n_train = int(0.8 * n)
    idx = np.arange(n)
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_tune, y_tune = X[n_train:], y[n_train:]

    # Per-position normalization on training set
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mu) / sd).astype(np.float32)

    Z_tr = normalize(X_tr)
    Z_tune = normalize(X_tune)

    # Model parameters
    # filters: (K, F), filter_bias: (K,), linear_w: (K, C), linear_b: (C,)
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        # Z: (N, d)
        N = Z.shape[0]
        # valid convolution: output length L = d - F + 1
        L = d - F + 1
        conv_out = np.zeros((N, K, L), np.float32)
        for k in range(K):
            for t in range(L):
                conv_out[:, k, t] = (Z[:, t:t+F] @ W_conv[k]) + b_conv[k]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global average pooling
        pooled = conv_out.mean(axis=2)  # (N, K)
        # linear
        logits = pooled @ W_lin + b_lin  # (N, C)
        return logits, pooled, conv_out

    def loss_grad(logits, y_true):
        # softmax cross-entropy gradient w.r.t logits
        N = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(N), y_true] -= 1.0
        return probs / N  # (N, C)

    def backward(grad_logits, pooled, conv_out, Z):
        # grad_logits: (N, C)
        # pooled: (N, K)
        # conv_out: (N, K, L) after ReLU
        # Z: (N, d)
        N = Z.shape[0]
        L = d - F + 1

        # Linear layer gradients
        grad_W_lin = pooled.T @ grad_logits + L2 * W_lin  # (K, C)
        grad_b_lin = grad_logits.sum(axis=0)              # (C,)

        # Gradient w.r.t pooled (N, K)
        grad_pooled = grad_logits @ W_lin.T               # (N, K)

        # Gradient through global average pooling: each conv_out[n,k,t] gets grad_pooled[n,k] / L
        grad_conv_out = np.zeros_like(conv_out)
        for k in range(K):
            grad_conv_out[:, k, :] = (grad_pooled[:, k:k+1] / L)

        # ReLU gradient
        grad_conv_out[conv_out == 0] = 0

        # Convolution gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        grad_Z = np.zeros_like(Z)

        for k in range(K):
            for t in range(L):
                # grad_W_conv[k] += Z[:, t:t+F].T @ grad_conv_out[:, k, t:t+1]
                grad_W_conv[k] += (Z[:, t:t+F].T @ grad_conv_out[:, k, t]).astype(np.float32)
                grad_b_conv[k] += grad_conv_out[:, k, t].sum()
                grad_Z[:, t:t+F] += np.outer(grad_conv_out[:, k, t], W_conv[k])

        grad_W_conv += L2 * W_conv
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin], grad_Z

    # Training loop with validation to pick best epoch
    best_acc = -1.0
    best_params = None
    best_epoch = 0
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for epoch in range(max_epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_batch = order[s:s+BATCH]
            Z_batch = Z_tr[idx_batch]
            y_batch = y_tr[idx_batch]

            logits, pooled, conv_out = forward(Z_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads, _ = backward(grad_logits, pooled, conv_out, Z_batch)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # Validation
        logits_tune, _, _ = forward(Z_tune)
        pred_tune = logits_tune.argmax(axis=1)
        acc = (pred_tune == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    print(f"Best epoch: {best_epoch}, tune acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on all data for best_epoch epochs
    Z_all = normalize(X)
    params = [np.zeros_like(p) for p in best_params]  # re-initialize
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            Z_batch = Z_all[idx_batch]
            y_batch = y[idx_batch]

            logits, pooled, conv_out = forward(Z_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads, _ = backward(grad_logits, pooled, conv_out, Z_batch)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    W_conv, b_conv, W_lin, b_lin = params

    # Write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, K, F, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    expected = 20 + 4 * (2 * d + K * F + K + K * C + C)
    assert len(header + body) == expected
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=64). Output is one byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, K, F, C
 *   float32 mean[d], std[d]
 *   float32 filters[K*F], filter_bias[K]
 *   float32 linear_w[K*C], linear_b[C] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64 || K != 8 || F != 5) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 20 + 4L * (2L * d + (long)K * F + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *filters = std + d;
    const float *filter_bias = filters + (long)K * F;
    const float *linear_w = filter_bias + K;
    const float *linear_b = linear_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * K * (d - F + 1));
    float *pooled = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    int L = d - F + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            znorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int kk = 0; kk < K; kk++) {
            const float *w = filters + kk * F;
            float b = filter_bias[kk];
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int f = 0; f < F; f++) {
                    sum += znorm[t + f] * w[f];
                }
                conv_out[kk * L + t] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int kk = 0; kk < K; kk++) {
            float sum = 0;
            for (int t = 0; t < L; t++) sum += conv_out[kk * L + t];
            pooled[kk] = sum / L;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int kk = 0; kk < K; kk++) {
                sum += pooled[kk] * linear_w[kk * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```