```hypothesis
Family: label-dftlr (DFT-magnitude logistic regression). The 64-sample windows are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) alter the spectral profile. Using the first 16 DFT magnitudes as features captures frequency content efficiently. A linear softmax classifier on these 16 features should separate normal vs anomalous windows better than per-timepoint linear models, with similar or lower compute cost (16 features vs 64). Failure: dev accuracy not exceeding label-linear baseline or CPU cost per item higher.
```
```python
"""label-dftlr: DFT-magnitude logistic regression for anomaly detection on 64-sample quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Feature extraction: convert bytes to floats via x = byte/255*8 - 4, compute magnitudes of DFT bins 1..16.
Train linear softmax (2 classes) with Adam, L2=1e-4, lr=0.01, batch=64, epochs=100.
Weights file: magic 0x4446544C ('DFTL'), int32 num_features (16), int32 num_classes (2),
float32 weights[16][2], float32 bias[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 100
NUM_FEATURES = 16  # DFT bins 1..16
NUM_CLASSES = 2
MAGIC = 0x4446544C  # 'DFTL' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_floats(byte_arr):
    # byte_arr: (n, 64) uint8
    # quantization: (x+4)/8*255 rounded -> x = byte/255*8 - 4
    return (byte_arr.astype(np.float32) / 255.0 * 8.0 - 4.0)


def dft_magnitudes(x, num_bins=16):
    # x: (n, 64) float32
    n, N = x.shape
    assert N == 64
    # precompute cos/sin for k=1..num_bins, n=0..63
    k_vals = np.arange(1, num_bins + 1, dtype=np.float32)  # (K,)
    n_vals = np.arange(N, dtype=np.float32)                # (N,)
    # angles: (K, N)
    angles = 2 * np.pi * k_vals[:, None] * n_vals[None, :] / N
    cos_t = np.cos(angles).astype(np.float32)  # (K, N)
    sin_t = np.sin(angles).astype(np.float32)
    # real = x @ cos_t.T, imag = x @ sin_t.T  -> (n, K)
    real = x @ cos_t.T
    imag = x @ sin_t.T
    mag = np.sqrt(real * real + imag * imag)
    return mag  # (n, K)


def softmax_grad(logits, y):
    # logits: (batch, C), y: (batch,) int
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64, f"Expected 64 bytes, got {d}"
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # feature extraction
    X_float = bytes_to_floats(X_bytes)
    X_feat = dft_magnitudes(X_float, NUM_FEATURES)  # (n, 16)

    n, k = X_feat.shape
    assert k == NUM_FEATURES

    rng = np.random.default_rng(SEED)
    # weights: (k, C), bias: (C,)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_feat[idx]
            yb = y[idx]
            logits = xb @ W + b
            grad = softmax_grad(logits, yb)  # (batch, C)
            gW = xb.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            # Adam update
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # write weights.bin
    out = struct.pack("<3i", MAGIC, NUM_FEATURES, NUM_CLASSES)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dftlr inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized sinusoid samples).
 * Output record: 1 byte (class 0 or 1).
 * Weights file: magic 0x4446544C, int32 num_features (16), int32 num_classes (2),
 * float32 weights[16][2], float32 bias[2]. */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4446544C) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = hd[1], C = hd[2];
    if (K != 16 || C != 2) { fprintf(stderr, "unexpected K=%d C=%d\n", K, C); return 3; }
    long expected = 12 + 4L * K * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute byte->float lookup
    float byte_to_float[256];
    for (int i = 0; i < 256; i++) byte_to_float[i] = (i / 255.0f) * 8.0f - 4.0f;

    // Precompute cos/sin for DFT bins 1..16, n=0..63
    const int N_SAMPLES = 64;
    float cos_tbl[16][64], sin_tbl[16][64];
    for (int k = 1; k <= 16; k++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * k * n / 64.0;
            cos_tbl[k-1][n] = cos(angle);
            sin_tbl[k-1][n] = sin(angle);
        }
    }

    float features[16];
    float scores[2];
    unsigned char xbuf[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        for (int j = 0; j < 64; j++) xbuf[j] = xi[j];
        // compute DFT magnitudes for bins 1..16
        for (int b_idx = 0; b_idx < 16; b_idx++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                float xf = byte_to_float[xbuf[n]];
                re += xf * cos_tbl[b_idx][n];
                im += xf * sin_tbl[b_idx][n];
            }
            features[b_idx] = sqrtf(re*re + im*im);
        }
        // linear classification
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 16; f++) {
            scores[0] += features[f] * W[f * 2 + 0];
            scores[1] += features[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```