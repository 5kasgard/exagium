```hypothesis
Family: label-1dcnn (tiny 1D CNN with one convolutional layer, ReLU, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-sample model cannot capture. A small convolutional layer (8 filters, kernel 5) learns local motifs; global pooling aggregates evidence; the whole model has ~200 parameters and runs in a few hundred CPU cycles.
Failure signal: If dev accuracy does not exceed label-linear by at least 1% (absolute), the extra complexity is not justified.
```

```python
"""label-1dcnn: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input 64 bytes -> per-position z-score -> Conv1D(8 filters, kernel 5, padding=same) -> ReLU
-> global average pooling -> Linear(2) -> softmax cross-entropy. Adam lr=1e-3, 200 epochs, batch 64.
Weights format: magic 0x434E4E31, d, F, K, C; then float32 arrays mean[d], std[d], W_conv[F*K], b_conv[F],
W_lin[F*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 200
F = 8          # number of filters
K = 5          # kernel size
PAD = K // 2   # padding for 'same'
C = 2          # classes (from card)
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sliding_window_view(x, window):
    """x: (batch, L), return (batch, L, window) with zero padding."""
    batch, L = x.shape
    pad = PAD
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    # shape (batch, L, window)
    return np.lib.stride_tricks.sliding_window_view(xp, window, axis=1)


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position mean/std (float64 for precision, then cast)
    mean = X_bytes.mean(axis=0).astype(np.float64)
    std = X_bytes.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    # Normalize
    X = (X_bytes.astype(np.float64) - mean) / std
    X = X.astype(np.float32)
    mean = mean.astype(np.float32)
    std = std.astype(np.float32)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Xavier for conv: fan_in = K, fan_out = F
    scale = math.sqrt(6.0 / (K + F))
    W_conv = rng.uniform(-scale, scale, (F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    # Linear: fan_in = F, fan_out = C
    scale2 = math.sqrt(6.0 / (F + C))
    W_lin = rng.uniform(-scale2, scale2, (F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # One-hot labels
    y_onehot = np.zeros((n, C), dtype=np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (batch, d)
            yb = y_onehot[idx]  # (batch, C)
            batch_size = x.shape[0]

            # Forward
            windows = sliding_window_view(x, K)          # (batch, d, K)
            conv = np.einsum('bij,fj->bif', windows, W_conv) + b_conv  # (batch, d, F)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)                     # (batch, F)
            logits = pool @ W_lin + b_lin                # (batch, C)
            probs = softmax(logits)

            # Loss gradient
            dlogits = probs - yb                         # (batch, C)

            # Backward linear
            dW_lin = pool.T @ dlogits                    # (F, C)
            db_lin = dlogits.sum(axis=0)                 # (C)
            dpool = dlogits @ W_lin.T                    # (batch, F)

            # Backward pool -> relu
            drelu = dpool[:, None, :] / d                # (batch, 1, F)

            # Backward ReLU
            dconv = drelu * (conv > 0)                   # (batch, d, F)

            # Backward conv
            dW_conv = np.einsum('bij,bif->fj', windows, dconv)  # (F, K)
            db_conv = dconv.sum(axis=(0, 1))                    # (F)

            # Gradient wrt windows (for input gradient, not needed for params)
            # We don't need dx because mean/std are fixed.

            grads = [dW_conv, db_conv, dW_lin, db_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    magic = 0x434E4E31  # "CNN1"
    # Layout: int32 magic, d, F, K, C; then float32 arrays in order
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean.tobytes() +
        std.tobytes() +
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
/* label-1dcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d],
 * W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]. */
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
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - PAD + kk;
                    float val = (idx >= 0 && idx < d) ? in_norm[idx] : 0.0f;
                    sum += val * wf[kk];
                }
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(in_norm); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```