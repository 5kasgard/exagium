```hypothesis
We propose a 1D CNN family (label-cnn1d) with 8 filters of kernel size 3, global average pooling, and a linear classifier. It should capture local temporal patterns (spikes, level shifts, frequency changes) better than a linear model on independent bytes, while remaining extremely lightweight (≈2k FLOPs/item). If dev accuracy does not exceed label-linear by at least 0.5%, the family does not justify its complexity.
```
```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> Conv1d(8 filters, kernel=3, padding=1) -> ReLU
-> GlobalAveragePooling -> Linear(2). Trained with Adam, cross-entropy, deterministic.
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

FILTERS = 8
KERNEL = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = KERNEL)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # Linear init (fan_in = FILTERS)
    lin_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv1d padding=1
        pad = np.pad(x, ((0,0),(1,1)), mode='constant')  # (B, d+2)
        # im2col: (B, d, KERNEL)
        cols = np.lib.stride_tricks.sliding_window_view(pad, KERNEL, axis=1)  # (B, d, KERNEL)
        # (B, d, KERNEL) @ (FILTERS, KERNEL)^T -> (B, d, FILTERS)
        conv_out = np.einsum('bdk,fk->bdf', cols, conv_w) + conv_b
        relu = np.maximum(conv_out, 0)
        # global average pooling over d
        pooled = relu.mean(axis=1)  # (B, FILTERS)
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, pooled, relu, cols

    def loss_grad(logits, y):
        # cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_log)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # (B, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, relu, cols = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # linear grads
            g_lin_w = pooled.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)

            # pooled grad
            g_pooled = g_logits @ lin_w.T  # (B, FILTERS)
            # relu grad
            g_relu = g_pooled[:, None, :] / xb.shape[1]  # (B, 1, FILTERS) broadcast to (B, d, FILTERS)
            g_relu[relu <= 0] = 0

            # conv grads
            # g_relu: (B, d, FILTERS), cols: (B, d, KERNEL)
            g_conv_w = np.einsum('bdf,bdk->fk', g_relu, cols) + L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0,1))

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, FILTERS, KERNEL, C
    header = struct.pack("<5i", 0x434E4E31, d, FILTERS, KERNEL, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2 || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1 (zero pad)
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * conv_w[(long)f * K + kk];
                }
                conv_out[(long)j * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int j = 0; j < d; j++) s += conv_out[(long)j * F + f];
            pooled[f] = s / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < F; f++) s += pooled[f] * lin_w[(long)f * C + c];
            logits[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```