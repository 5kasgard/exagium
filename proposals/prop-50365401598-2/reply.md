```hypothesis
Family: label-conv1d (two-layer 1D CNN with global pooling).  
Why: The anomalies are local (spike), sustained (level shift), or periodic (frequency change). Small 1D convolutions can detect such patterns translation-invariantly, and global pooling aggregates evidence across the 64-sample window. A tiny CNN (≈500 params) should outperform per-position linear models on this structured signal while staying extremely fast at inference.  
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% (absolute) at similar or lower CPU cost, the inductive bias does not help for this quantization/noise level.
```

```python
"""label-conv1d: two-layer 1D CNN with global average pooling for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: input (64,1) -> Conv1D(8 filters, kernel=3, pad=1) -> ReLU
            -> Conv1D(16 filters, kernel=3, pad=1) -> ReLU
            -> GlobalAvgPool -> Linear(2) -> logits.
Exported weights: magic 0x434F4E56, d, C, F1, K1, F2, K2; float32 mean[d], std[d],
conv1_w[F1,1,K1], conv1_b[F1], conv2_w[F2,F1,K2], conv2_b[F2], fc_w[F2,C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F1, K1, F2, K2 = 8, 3, 16, 3  # filters, kernel sizes
PAD1, PAD2 = K1 // 2, K2 // 2  # same padding


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d(x, w, b, pad):  # x: (N, Cin, L), w: (Cout, Cin, K), b: (Cout,)
    N, Cin, L = x.shape
    Cout, _, K = w.shape
    Lout = L + 2 * pad - K + 1
    xpad = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode='constant')
    out = np.zeros((N, Cout, Lout), dtype=np.float32)
    for c_out in range(Cout):
        for c_in in range(Cin):
            for k in range(K):
                out[:, c_out, :] += xpad[:, c_in, k:k + Lout] * w[c_out, c_in, k]
        out[:, c_out, :] += b[c_out]
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Normalize per position
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = X[:, None, :]  # (N, 1, 64)

    # Initialize weights
    conv1_w = (rng.uniform(-1, 1, (F1, 1, K1)) * math.sqrt(6.0 / (1 * K1))).astype(np.float32)
    conv1_b = np.zeros(F1, np.float32)
    conv2_w = (rng.uniform(-1, 1, (F2, F1, K2)) * math.sqrt(6.0 / (F1 * K2))).astype(np.float32)
    conv2_b = np.zeros(F2, np.float32)
    fc_w = (rng.uniform(-1, 1, (F2, C)) * math.sqrt(6.0 / F2)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            # Forward
            h1 = conv1d(x, conv1_w, conv1_b, PAD1)
            h1 = np.maximum(h1, 0)
            h2 = conv1d(h1, conv2_w, conv2_b, PAD2)
            h2 = np.maximum(h2, 0)
            pooled = h2.mean(axis=2)  # (B, F2)
            logits = pooled @ fc_w + fc_b
            # Backward
            g_logits = softmax_grad(logits, yy)  # (B, C)
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ fc_w.T  # (B, F2)
            g_h2 = g_pooled[:, :, None] / h2.shape[2]  # (B, F2, 1) broadcast to (B, F2, L)
            g_h2 = g_h2 * (h2 > 0)
            # conv2 backward
            g_conv2_w = np.zeros_like(conv2_w)
            g_conv2_b = g_h2.sum(axis=(0, 2))
            g_h1 = np.zeros_like(h1)
            for c_out in range(F2):
                for c_in in range(F1):
                    for k in range(K2):
                        g_conv2_w[c_out, c_in, k] = (g_h2[:, c_out, :] * h1[:, c_in, k:k + h2.shape[2]]).sum()
                        g_h1[:, c_in, k:k + h2.shape[2]] += g_h2[:, c_out, :] * conv2_w[c_out, c_in, k]
            g_conv2_w += L2 * conv2_w
            g_h1 = g_h1 * (h1 > 0)
            # conv1 backward
            g_conv1_w = np.zeros_like(conv1_w)
            g_conv1_b = g_h1.sum(axis=(0, 2))
            for c_out in range(F1):
                for c_in in range(1):
                    for k in range(K1):
                        g_conv1_w[c_out, c_in, k] = (g_h1[:, c_out, :] * x[:, c_in, k:k + h1.shape[2]]).sum()
            g_conv1_w += L2 * conv1_w

            grads = [g_conv1_w, g_conv1_b, g_conv2_w, g_conv2_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<7i", magic, d, C, F1, K1, F2, K2)
    body = (mean.astype("<f4").tobytes() + std.astype("<f4").tobytes() +
            conv1_w.astype("<f4").tobytes() + conv1_b.astype("<f4").tobytes() +
            conv2_w.astype("<f4").tobytes() + conv2_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 28 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F1 = hd[3], K1 = hd[4], F2 = hd[5], K2 = hd[6];
    if (d != 64 || C != 2 || F1 != 8 || K1 != 3 || F2 != 16 || K2 != 3) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    int PAD1 = K1 / 2, PAD2 = K2 / 2;
    size_t expected = 28 +
        (size_t)d * 4 * 2 +                     // mean, std
        (size_t)F1 * 1 * K1 * 4 + F1 * 4 +      // conv1_w, conv1_b
        (size_t)F2 * F1 * K2 * 4 + F2 * 4 +     // conv2_w, conv2_b
        (size_t)F2 * C * 4 + C * 4;             // fc_w, fc_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv1_w = p; p += F1 * 1 * K1;
    const float *conv1_b = p; p += F1;
    const float *conv2_w = p; p += F2 * F1 * K2;
    const float *conv2_b = p; p += F2;
    const float *fc_w    = p; p += F2 * C;
    const float *fc_b    = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *in_buf  = malloc(sizeof(float) * d);
    float *h1      = malloc(sizeof(float) * F1 * d);
    float *h2      = malloc(sizeof(float) * F2 * d);
    float *pooled  = malloc(sizeof(float) * F2);
    float *logits  = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mean[j]) / std[j];

        // Conv1: (1, d) -> (F1, d) with kernel K1, pad PAD1
        for (int f = 0; f < F1; f++) {
            const float *w = conv1_w + f * K1;
            float b = conv1_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K1; kk++) {
                    int idx = t - PAD1 + kk;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * w[kk];
                }
                h1[f * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Conv2: (F1, d) -> (F2, d) with kernel K2, pad PAD2
        for (int f = 0; f < F2; f++) {
            const float *w = conv2_w + f * F1 * K2;
            float b = conv2_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int c = 0; c < F1; c++) {
                    for (int kk = 0; kk < K2; kk++) {
                        int idx = t - PAD2 + kk;
                        if (idx >= 0 && idx < d) sum += h1[c * d + idx] * w[c * K2 + kk];
                    }
                }
                h2[f * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F2; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += h2[f * d + t];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F2; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```