```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: The anomaly signal is temporal; a small 1D CNN can learn local patterns (spikes, level shifts, frequency changes) that a linear model misses, while staying extremely lightweight (≈130 parameters). The per-position z-scoring preserves the sinusoidal shape, and the CNN's translation invariance matches the sliding-window nature of the anomalies.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel=5, padding=2, ReLU)
-> GlobalAvgPool -> Dense(2). Adam lr=1e-3, L2=1e-4, batch=64, epochs=200.
Weights format (little-endian):
  magic(0x434E4E31), d, num_filters, kernel_size, C
  mean[d], std[d], conv_W[num_filters*kernel_size], conv_b[num_filters],
  dense_W[num_filters*C], dense_b[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 200
NUM_FILTERS, KERNEL_SIZE = 16, 5
PADDING = KERNEL_SIZE // 2  # 2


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

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-scoring on full training set
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, d)

    # Split: last 20% for validation (tuning), first 80% for training
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X_norm[train_idx], y[train_idx]
    X_val, y_val = X_norm[val_idx], y[val_idx]
    n_train = X_train.shape[0]

    # He init for conv (fan_in = KERNEL_SIZE), Xavier for dense
    scale_conv = math.sqrt(2.0 / KERNEL_SIZE)
    conv_W = rng.uniform(-scale_conv, scale_conv, (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    scale_dense = math.sqrt(6.0 / (NUM_FILTERS + C))
    dense_W = rng.uniform(-scale_dense, scale_dense, (NUM_FILTERS, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # Pad
        padded = np.pad(Xb, ((0, 0), (PADDING, PADDING)), mode='constant')
        # Sliding windows: (B, d, KERNEL_SIZE)
        windows = np.lib.stride_tricks.sliding_window_view(padded, KERNEL_SIZE, axis=1)
        # Conv: (B, d, NUM_FILTERS)
        conv_out = np.einsum('bdk,fk->bdf', windows, conv_W) + conv_b
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        pooled = relu_out.mean(axis=1)  # (B, NUM_FILTERS)
        # Dense
        logits = pooled @ dense_W + dense_b  # (B, C)
        return logits, pooled, relu_out, windows

    def loss_and_grad(Xb, yb):
        B = Xb.shape[0]
        logits, pooled, relu_out, windows = forward(Xb)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        dlogits = probs / B  # (B, C)

        # Dense gradients
        d_dense_W = pooled.T @ dlogits + L2 * dense_W
        d_dense_b = dlogits.sum(axis=0)

        # Backprop through pooling and ReLU
        dpooled = dlogits @ dense_W.T  # (B, NUM_FILTERS)
        drelu = dpooled[:, None, :] / d  # (B, 1, NUM_FILTERS) -> broadcast to (B, d, NUM_FILTERS)
        drelu = drelu * (relu_out > 0)  # (B, d, NUM_FILTERS)

        # Conv gradients
        d_conv_b = drelu.sum(axis=(0, 1))
        d_conv_W = np.einsum('bdk,bdf->fk', windows, drelu) + L2 * conv_W

        return [d_conv_W, d_conv_b, d_dense_W, d_dense_b]

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_batch = order[s:s + BATCH]
            Xb, yb = X_train[idx_batch], y_train[idx_batch]
            grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights (using full training set statistics)
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_W.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*4 + (size_t)d*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (size_t)F * K;
    const float *dense_W = conv_b + F;
    const float *dense_b = dense_W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64], padded[68], conv_out[64][16], pooled[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mean[j]) / std[j];

        // Pad
        memset(padded, 0, 68 * sizeof(float));
        memcpy(padded + 2, in_buf, 64 * sizeof(float));

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += padded[t + kk] * w[kk];
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pooled[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_W[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```