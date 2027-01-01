```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head) on per-position z-scored bytes.
Why: Anomalies are local temporal patterns (spikes, level-shift edges, frequency changes) that convolution captures better than position-wise linear models. The model has ~200 parameters, trains in seconds, and adds only ~200 FLOPs/item over linear.
Failure signal: Dev accuracy not above label-linear, or learned filters show no specialization (e.g., all near-zero or identical).
```
```python
"""label-conv1d: 1D CNN for fixed-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1d(1, 8, kernel=5, padding=2) -> ReLU -> GlobalAvgPool -> Linear(8, 2).
Exported weights: magic, d, C, F, K; float32 mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5  # filters, kernel size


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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # He initialization for ReLU
    fan_in_conv = K  # in_channels=1
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in_conv), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fan_in_lin = F
    lin_w = rng.normal(0, math.sqrt(2.0 / fan_in_lin), (C, F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, d, F)
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    idx_x = np.arange(d) - (K // 2) + k
                    valid = (idx_x >= 0) & (idx_x < d)
                    if valid.any():
                        conv_out[valid, f] += x[:, idx_x[valid]] * conv_w[f, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (B, F)
            logits = pool_out @ lin_w.T + lin_b  # (B, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B  # (B, C)

            # Backward
            dlin_w = dlogits.T @ pool_out + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w  # (B, F)
            drelu = dpool[:, None, :] * (conv_out > 0)  # (B, d, F)

            dconv_w = np.zeros((F, K), np.float32)
            dconv_b = np.zeros(F, np.float32)
            dx = np.zeros((B, d), np.float32)

            for f in range(F):
                dconv_b[f] = drelu[:, :, f].sum()
                for k in range(K):
                    idx_x = np.arange(d) - (K // 2) + k
                    valid = (idx_x >= 0) & (idx_x < d)
                    if valid.any():
                        # weight grad
                        dconv_w[f, k] = np.sum(drelu[valid, f] * x[:, idx_x[valid]])
                        # input grad
                        dx[:, idx_x[valid]] += drelu[valid, f][:, None] * conv_w[f, k]
            dconv_w += L2 * conv_w

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x414E4F4D  # 'ANOM'
    header = struct.pack("<5i", magic, d, C, F, K)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weight format: magic(0x414E4F4D), d, C, F, K; float32 mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 2L * d + (long)F * K + F + (long)C * F + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std = p; p += d;
    const float *conv_w = p; p += (long)F * K;
    const float *conv_b = p; p += F;
    const float *lin_w = p; p += (long)C * F;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[64][8];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float val = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - (K / 2) + kk;
                    if (idx >= 0 && idx < d) val += xn[idx] * conv_w[f * K + kk];
                }
                conv_out[t][f] = val > 0.0f ? val : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float val = lin_b[c];
            for (int f = 0; f < F; f++) val += pool[f] * lin_w[c * F + f];
            logits[c] = val;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```