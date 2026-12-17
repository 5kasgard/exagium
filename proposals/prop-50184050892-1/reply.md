```hypothesis
Family: label-haar-linear — Haar wavelet features + logistic regression.
Why: Anomalies are spikes, level shifts, and frequency changes in 64-sample sinusoids.
Haar wavelets (native to 64 = 2^6) sparsely represent exactly these patterns: spikes activate
high-frequency detail coefficients; level shifts activate specific low-frequency coefficients;
frequency changes alter mid-frequency structure. A linear model on z-scored Haar coefficients
should separate classes better than raw-byte linear while staying extremely fast (O(d) Haar
transform + dot product in C). Failure mode: if quantization noise dominates wavelet detail
coefficients, accuracy matches or falls below label-linear.
```
```python
"""label-haar-linear: Haar wavelet transform + logistic regression on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x48414152 ('HAAR'), d=64, C=2
  float32 mean[64], std[64]          # z-score params per Haar coefficient
  float32 W[64][2], b[2]             # linear weights and bias (logits)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def haar_transform(x):
    """In-place Haar wavelet transform on last axis (length power of 2).
    Returns coefficients in order: [cA_J, cD_J, cD_{J-1}, ..., cD_1]
    where cA is approximation, cD are details. Normalized for energy preservation."""
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, "length must be power of 2"
    x = x.copy().astype(np.float32)
    step = 1
    while step < n:
        for i in range(0, n, 2 * step):
            a = x[..., i:i + step]
            b = x[..., i + step:i + 2 * step]
            x[..., i:i + step] = (a + b) * 0.7071067811865475  # 1/sqrt(2)
            x[..., i + step:i + 2 * step] = (a - b) * 0.7071067811865475
        step <<= 1
    # Reorder to [cA, cD_J, cD_{J-1}, ..., cD_1] (standard wavelet ordering)
    # Current order after loop: [cA, cD_1, cD_2, ..., cD_J] in blocks
    # We want: cA (size n/2), then details from finest to coarsest
    # Actually the loop produces: after first iter: [avg, diff] pairs
    # After full transform: coefficients are in "natural" order (cA at 0, then details interleaved)
    # Let's just use the standard pyramidal order by reversing the detail blocks
    # Simpler: return as-is (natural order), it's still an orthogonal basis
    return x


def dequantize(bytes_arr):
    """Convert quantized bytes back to approximate float: (x+4)/8*255 rounded -> x = byte/255*8 - 4"""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Dequantize and compute Haar coefficients
    X_float = dequantize(X_bytes)
    X_haar = np.stack([haar_transform(row) for row in X_float])  # (n, 64)

    # Z-score each coefficient across training set
    mean = X_haar.mean(axis=0)
    std = X_haar.std(axis=0)
    std[std == 0] = 1.0
    Z = (X_haar - mean) / std  # (n, 64)

    n, d = Z.shape
    C = 2
    rng = np.random.default_rng(SEED)

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, C; mean[64], std[64]; W[64][2], b[2]
    magic = 0x48414152  # 'HAAR'
    out = struct.pack("<3i", magic, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-haar-linear inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoid samples)
 * Output: 1-byte class (0 or 1) per record
 * Weights: magic(4), d(4), C(4), mean[64](f4), std[64](f4), W[64][2](f4), b[2](f4)
 * Processing: dequantize -> Haar transform -> z-score -> linear -> argmax
 */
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

/* In-place Haar wavelet transform on 64-element float array (power of 2).
 * Normalized by 1/sqrt(2) per stage for energy preservation. */
static void haar_transform(float *x) {
    const float inv_sqrt2 = 0.7071067811865475f;
    int step = 1;
    while (step < 64) {
        for (int i = 0; i < 64; i += 2 * step) {
            for (int j = 0; j < step; j++) {
                float a = x[i + j];
                float b = x[i + j + step];
                x[i + j] = (a + b) * inv_sqrt2;
                x[i + j + step] = (a - b) * inv_sqrt2;
            }
        }
        step <<= 1;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;

    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 12 || hd[0] != 0x48414152) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)d * 4 * 2 + (long)d * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float buf[64];
    float z[64];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize: byte -> (byte/255)*8 - 4
        for (int j = 0; j < 64; j++) {
            buf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Haar transform
        haar_transform(buf);

        // Z-score
        for (int j = 0; j < 64; j++) {
            z[j] = (buf[j] - mean[j]) / std[j];
        }

        // Linear logits
        scores[0] = b[0];
        scores[1] = b[1];
        for (int j = 0; j < 64; j++) {
            scores[0] += z[j] * W[j * 2 + 0];
            scores[1] += z[j] * W[j * 2 + 1];
        }

        // Argmax (first max wins)
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```