```hypothesis
The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) that a per-byte linear model cannot capture. A tiny 1D CNN (8 filters, kernel 3, global average pooling, 2-class dense) learns local temporal features and should beat label-linear on dev accuracy while adding only ~1700 FLOPs/item. If it does not improve accuracy, the anomalies are either not locally distinguishable or the linear model already captures sufficient statistics.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position normalization -> Conv1D(8 filters, kernel=3, padding=1) -> ReLU
-> GlobalAveragePooling -> Dense(2). Trained with Adam (lr=3e-3, L2=1e-4, batch=64).
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[K][F], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FILTERS, KERNEL = 8, 3  # kernel size 3, padding=1 (same length)
PAD = KERNEL // 2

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and FILTERS == 8 and KERNEL == 3

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # He-init for ReLU
    fan_in_conv = KERNEL * 1
    scale_conv = math.sqrt(6.0 / fan_in_conv)
    conv_w = (rng.uniform(-1, 1, (KERNEL, FILTERS)) * scale_conv).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)

    fan_in_dense = FILTERS
    scale_dense = math.sqrt(6.0 / fan_in_dense)
    dense_w = (rng.uniform(-1, 1, (FILTERS, C)) * scale_dense).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Pre-padded input for convolution (n, d+2)
    Xp = np.pad(Xn, ((0,0), (PAD, PAD)), mode='constant', constant_values=0.0).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xp[idx]          # (B, d+2)
            yy = y[idx]          # (B,)
            B = len(yy)

            # Forward
            # Conv: for each filter, compute h[b, t] = sum_k x[b, t+k] * w[k, f] + b[f]
            h = np.zeros((B, d, FILTERS), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    h[:, :, f] += x[:, k:k+d, np.newaxis] * conv_w[k, f]
                h[:, :, f] += conv_b[f]
            a = np.maximum(h, 0)  # ReLU
            p = a.mean(axis=1)    # (B, FILTERS)
            logits = p @ dense_w + dense_b  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backward dense
            grad_dense_w = p.T @ grad_logits  # (FILTERS, C)
            grad_dense_b = grad_logits.sum(axis=0)  # (C,)
            grad_p = grad_logits @ dense_w.T  # (B, FILTERS)

            # Backward pool + ReLU
            grad_a = grad_p[:, np.newaxis, :] / d  # (B, 1, FILTERS)
            grad_h = grad_a * (h > 0)  # (B, d, FILTERS)

            # Backward conv
            grad_conv_w = np.zeros((KERNEL, FILTERS), np.float32)
            grad_conv_b = np.zeros(FILTERS, np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[k, f] = np.sum(grad_h[:, :, f] * x[:, k:k+d])
                grad_conv_b[f] = np.sum(grad_h[:, :, f])

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) + LR * L2 * p

    # Export weights
    # Header: magic, d, FILTERS, KERNEL, C (5 int32)
    header = struct.pack("<5i", 0x434E4E31, d, FILTERS, KERNEL, C)
    # mean, std (float32)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv_w (KERNEL, FILTERS), conv_b (FILTERS)
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    # dense_w (FILTERS, C), dense_b (C)
    body += dense_w.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L + 4L * (2L * d + K * F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + K * F;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float h[64][8];
    float p[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 1 + kk;
                    if (idx >= 0 && idx < d) {
                        acc += norm[idx] * conv_w[kk * F + f];
                    }
                }
                h[t][f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += h[t][f];
            p[f] = sum / d;
        }

        // Dense
        float logits[2];
        for (int c = 0; c < C; c++) {
            float acc = dense_b[c];
            for (int f = 0; f < F; f++) {
                acc += p[f] * dense_w[f * C + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```