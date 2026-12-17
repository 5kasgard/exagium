```hypothesis
Family: label-featlinear (hand-crafted temporal/spectral features + linear classifier).
Why: The anomaly types (spike, level shift, frequency change) manifest in derivatives and spectrum.
       A linear model on 203 engineered features (raw, differences, stats, FFT magnitudes) should capture these
       better than per-position bytes alone, while staying extremely fast at inference (no hidden layer).
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear.
```

```python
"""label-featlinear: hand-crafted features + linear classifier for anomaly detection.
Features per 64-byte window:
  64 raw bytes (z-scored per position)
  63 first differences
  62 second differences
  4 global stats (mean, std, min, max)
  10 FFT magnitudes (freq 1..10 of dequantized signal)
Total 203 features. Linear softmax trained with Adam (same hyper-params as label-linear).
Weights format: magic 0x46454154, d, F, C; float32 mean[F], std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
D = 64
C = 2
# Feature indices
RAW_END = 64
DIFF1_END = RAW_END + 63
DIFF2_END = DIFF1_END + 62
STAT_END = DIFF2_END + 4
FFT_END = STAT_END + 10
F = FFT_END  # 203


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    """Convert uint8 bytes to float in [-4, 4]."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32."""
    n = X_bytes.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    # Raw bytes
    feats[:, :RAW_END] = X_bytes.astype(np.float32)
    # First differences
    feats[:, RAW_END:DIFF1_END] = X_bytes[:, 1:].astype(np.float32) - X_bytes[:, :-1].astype(np.float32)
    # Second differences
    feats[:, DIFF1_END:DIFF2_END] = (X_bytes[:, 2:].astype(np.float32)
                                     - 2 * X_bytes[:, 1:-1].astype(np.float32)
                                     + X_bytes[:, :-2].astype(np.float32))
    # Global stats
    feats[:, DIFF2_END] = X_bytes.mean(axis=1)
    feats[:, DIFF2_END + 1] = X_bytes.std(axis=1)
    feats[:, DIFF2_END + 2] = X_bytes.min(axis=1)
    feats[:, DIFF2_END + 3] = X_bytes.max(axis=1)
    # FFT magnitudes (freq 1..10)
    X_f = dequantize(X_bytes)  # (n, 64)
    # Use numpy FFT for training (matches C's DFT definition)
    fft = np.fft.rfft(X_f, axis=1)  # (n, 33) complex
    mag = np.abs(fft[:, 1:11])      # (n, 10)
    feats[:, STAT_END:FFT_END] = mag
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X_bytes)
    n, F_act = Z.shape
    assert F_act == F

    # Z-score per feature
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # Linear model: W (F, C), b (C)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, D, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlinear inference: ./infer weights.bin in.rec N
 * Features: 64 raw, 63 diff1, 62 diff2, 4 stats, 10 FFT mags (freq 1..10).
 * Linear softmax, output argmax class (0 or 1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 203 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *b    = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute DFT cos/sin tables for frequencies 1..10, 64 samples. */
    float cos_tbl[10][64], sin_tbl[10][64];
    for (int k = 1; k <= 10; k++) {
        for (int n = 0; n < 64; n++) {
            float angle = -2.0f * M_PI * k * n / 64.0f;
            cos_tbl[k-1][n] = cosf(angle);
            sin_tbl[k-1][n] = sinf(angle);
        }
    }

    float *feat = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Raw bytes as float */
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];

        /* First differences */
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j+1] - (float)xi[j];

        /* Second differences */
        for (int j = 0; j < 62; j++) feat[64 + 63 + j] = (float)xi[j+2] - 2.0f*(float)xi[j+1] + (float)xi[j];

        /* Global stats */
        float sum = 0.0f, sum2 = 0.0f, minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean_raw = sum / 64.0f;
        float std_raw = sqrtf(fmaxf(0.0f, sum2/64.0f - mean_raw*mean_raw));
        feat[64+63+62] = mean_raw;
        feat[64+63+62+1] = std_raw;
        feat[64+63+62+2] = minv;
        feat[64+63+62+3] = maxv;

        /* FFT magnitudes (freq 1..10) on dequantized signal */
        for (int k = 1; k <= 10; k++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                float val = (xi[n] / 255.0f) * 8.0f - 4.0f;
                re += val * cos_tbl[k-1][n];
                im += val * sin_tbl[k-1][n];
            }
            feat[64+63+62+4 + (k-1)] = sqrtf(re*re + im*im);
        }

        /* Z-score and linear logits */
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < F; j++) {
            float z = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) logits[c] += z * W[(long)j * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```