```hypothesis
Family: label-cnn1d (1D convolutional neural network with global average pooling).
Why: The input is a 64-sample time series where anomalies (spike, level shift, frequency change) are local temporal patterns. A small 1D CNN learns translation-invariant filters that detect these patterns, then aggregates with global average pooling for a compact representation. This exploits the sequential structure far better than the per-position linear model (label-linear) which uses 16384 features and ignores locality. The CNN has only ~400 parameters, so it trains fast, generalizes well, and runs at very low CPU cost.
Failure signal: If dev accuracy does not exceed label-linear, or if inference instructions per item are higher.
```

```python
"""1D CNN for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position normalization -> Conv1D(kernel=5, filters=32, padding=same) -> ReLU -> GlobalAvgPool -> Linear(2).
Exported weights: magic, K, C1, L, C, mean[64], std[64], conv_w[C1][K], conv_b[C1], fc_w[C1][2], fc_b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on last 20% of train.in as tuning split)
KERNEL = 5
FILTERS = 32
EPOCHS = 50
BATCH = 64
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col_1d(x, k):  # x: (N, L, 1) -> (N, L, k)
    N, L, _ = x.shape
    pad = k // 2
    xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    strides = (xp.strides[0], xp.strides[1], xp.strides[1])
    return np.lib.stride_tricks.as_strided(xp, (N, L, k), strides, writeable=False)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, L = X.shape
    C = card["classes"]
    assert L == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32) + 1e-6
    Xn = ((X - mean) / std).astype(np.float32)  # (n, 64)
    Xn = Xn[:, :, None]  # (n, 64, 1)

    # Parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Adam training
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]  # (b, 64, 1)
            yb = y[idx]

            # Forward
            col = im2col_1d(x, KERNEL)  # (b, 64, 5)
            conv_out = np.einsum('bij,fj->bif', col, conv_w) + conv_b  # (b, 64, FILTERS)
            relu = np.maximum(conv_out, 0)
            gap = relu.mean(axis=1)  # (b, FILTERS)
            logits = gap @ fc_w + fc_b  # (b, 2)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)  # (b, 2)

            # Backward
            grad_fc_w = gap.T @ grad_logits  # (FILTERS, 2)
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_w.T  # (b, FILTERS)
            grad_relu = grad_gap[:, None, :] / 64.0  # (b, 1, FILTERS)
            grad_relu = grad_relu * (conv_out > 0)  # (b, 64, FILTERS)
            grad_conv_w = np.einsum('bij,bif->fj', col, grad_relu)  # (FILTERS, 5)
            grad_conv_b = grad_relu.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, KERNEL, FILTERS, L, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label-cnn1d: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = hd[1], C1 = hd[2], L = hd[3], C = hd[4];
    if (K != 5 || C1 != 32 || L != 64 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)L * 4 * 2 + (long)C1 * K * 4 + (long)C1 * 4 + (long)C1 * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + L;
    const float *conv_w = std + L;
    const float *conv_b = conv_w + (long)C1 * K;
    const float *fc_w = conv_b + C1;
    const float *fc_b = fc_w + (long)C1 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc((size_t)L * C1 * sizeof(float));
    float *gap = (float *)malloc((size_t)C1 * sizeof(float));
    float *logits = (float *)malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < L; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D + ReLU
        for (int f = 0; f < C1; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - K/2 + kk;
                    if (idx >= 0 && idx < L) sum += xn[idx] * w[kk];
                }
                conv_out[t * C1 + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < C1; f++) {
            float sum = 0;
            for (int t = 0; t < L; t++) sum += conv_out[t * C1 + f];
            gap[f] = sum / L;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < C1; f++) sum += gap[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```