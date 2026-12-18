```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, global average pooling) on per-position z-scored bytes captures local spikes, level shifts, and frequency changes better than a linear model. It adds only ~200 parameters and a few hundred multiply-adds per item. If dev accuracy does not exceed label-linear by >0.5%, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, padding='same', ReLU)
-> GlobalAvgPool -> Dense(2). Trained with Adam (lr=3e-3, L2=1e-4), batch=64, epochs=min(100, ceil(600000/n)).
Weights exported as binary: magic, d, F, K, C, mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
FILTERS, KERNEL = 8, 5  # conv hyperparameters fixed for the family


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64, "Expect 64-byte input"
    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization (float32)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std  # (n, d)

    # Initialize weights
    # conv: (F, K) -> we treat as 1 input channel, so shape (F, K)
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # dense: (F, C)
    dense_w = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # Helper: forward pass returning logits and intermediates for backprop
    def forward(x):
        # x: (batch, d)
        # conv1d with padding='same' -> output (batch, d, F)
        # We implement as matrix multiplication for simplicity (small sizes)
        batch = x.shape[0]
        # im2col: each position has a window of size K
        pad = KERNEL // 2
        x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
        # shape (batch, d, K)
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)
        # conv: (batch, d, K) @ (K, F) -> (batch, d, F)
        conv_out = np.einsum('bdk,kf->bdf', windows, conv_w) + conv_b  # (batch, d, F)
        relu_out = np.maximum(conv_out, 0)
        # global average pool over time (axis=1)
        pooled = relu_out.mean(axis=1)  # (batch, F)
        logits = pooled @ dense_w + dense_b  # (batch, C)
        return logits, relu_out, pooled

    def softmax_grad(logits, y_idx):
        # logits: (batch, C), y_idx: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)  # (batch, C)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            logits, relu_out, pooled = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (batch, C)

            # Backprop through dense
            g_dense_w = pooled.T @ g_logits + L2 * dense_w
            g_dense_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ dense_w.T  # (batch, F)

            # Backprop through global avg pool
            g_relu = g_pooled[:, None, :] / d  # (batch, 1, F) -> broadcast to (batch, d, F)

            # Backprop through ReLU
            g_conv = g_relu * (relu_out > 0)  # (batch, d, F)

            # Backprop through conv
            # g_conv_w: (K, F) = sum over batch and time of windows * g_conv
            # windows: (batch, d, K)
            g_conv_w = np.einsum('bdk,bdf->kf', windows, g_conv) + L2 * conv_w
            g_conv_b = g_conv.sum(axis=(0, 1))

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t = epoch * (n // BATCH) + (s // BATCH) + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434F4E31  # 'CON1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        dense_w.astype("<f4").tobytes() +
        dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1).
 * Weights layout (little-endian):
 *   int32 magic=0x434F4E31, d, F, K, C
 *   float mean[d], std[d]
 *   float conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]
 * Convolution: padding='same', stride=1, ReLU, global average pool, dense. */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d with padding='same'
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }
        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_w[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(x_norm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```