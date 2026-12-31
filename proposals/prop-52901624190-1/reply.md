```hypothesis
Family: specfeat — spectral+statistical features (16 dims) fed to a tiny 1-hidden-layer ReLU MLP (16 units).
Why: The data are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. A handful of
time-domain moments and DFT magnitudes at the first 8 harmonics capture these distortions far more compactly than
per-byte lookup tables. The MLP adds minimal non-linearity to separate the classes. Expected win: >0.98 accuracy at
~2–3× lower instruction count than label-linear. Failure sign: dev accuracy ≤0.97 or feature extraction dominates cost.
```
```python
"""specfeat: 16 hand-crafted features (8 time-domain + 8 DFT magnitudes) -> 16-unit ReLU MLP -> 2-class logits.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed=1, numpy only)"""
import json, math, struct, sys

import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
DFT_BINS = 8   # bins 1..8 (0 is DC, handled by mean)
FEAT_DIM = 8 + DFT_BINS  # 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte*8/255 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0)) - 4.0


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n, 64) float32
    feats = np.empty((n, FEAT_DIM), dtype=np.float32)

    # Time-domain (8 features)
    feats[:, 0] = X.mean(axis=1)                         # mean
    feats[:, 1] = X.std(axis=1)                          # std
    feats[:, 2] = X.max(axis=1) - X.min(axis=1)          # range
    diff1 = np.diff(X, axis=1)                           # (n, 63)
    feats[:, 3] = np.mean(np.abs(diff1), axis=1)         # mean |diff1|
    feats[:, 4] = diff1.std(axis=1)                      # std diff1
    feats[:, 5] = np.max(np.abs(diff1), axis=1)          # max |diff1|
    diff2 = np.diff(diff1, axis=1)                       # (n, 62)
    feats[:, 6] = np.mean(np.abs(diff2), axis=1)         # mean |diff2|
    feats[:, 7] = np.sum(X * X, axis=1)                  # total power

    # DFT magnitudes at bins 1..8 (8 features)
    # 64-point DFT: X[k] = sum_n x[n] * exp(-2j*pi*k*n/64)
    # We only need |X[k]| for k=1..8. Compute via explicit sum (small, deterministic).
    n_samples = 64
    for k in range(1, DFT_BINS + 1):
        angles = -2.0 * math.pi * k * np.arange(n_samples) / n_samples
        cos_t = np.cos(angles).astype(np.float32)
        sin_t = np.sin(angles).astype(np.float32)
        re = X @ cos_t
        im = X @ sin_t
        feats[:, 7 + k] = np.sqrt(re * re + im * im)     # magnitude

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, 16) float32
    n, k = Z.shape
    assert k == FEAT_DIM

    # Standardize features on training set (store mean/std for inference)
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    # MLP: k -> HIDDEN (ReLU) -> C
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights: magic, d, H, C, feat_mean[16], feat_std[16], W1[16*16], b1[16], W2[16*2], b2[2]
    # All float32 little-endian
    magic = 0x53504543  # 'SPEC'
    d = card["input"]["bytes"]
    H = HIDDEN
    out = struct.pack("<4i", magic, d, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* specfeat inference: ./infer weights.bin in.rec N
 * 16 features (8 time + 8 DFT mags) -> 16 ReLU -> 2 logits -> argmax.
 * Weights layout (float32 LE): magic, d, H, C, feat_mean[16], feat_std[16], W1[16*16], b1[16], W2[16*2], b2[2]. */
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
    float *wf = (float *)wb;

    // Header: 4 int32
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hi = (int32_t *)wb;
    if (hi[0] != 0x53504543) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hi[1], H = hi[2], C = hi[3];
    if (d != 64 || H != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight bytes: 16 + 16*2 + 16*16 + 16 + 16*2 + 2 = 16*2=32 for mean/std + 256+16+32+2=306 floats = 338 floats + 4 ints = 338*4+16=1368
    long expected = 16 + (long)(16 + 16 + 16*16 + 16 + 16*2 + 2) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = wf + 4;  // skip 4 int32 = 16 bytes = 4 floats
    float *feat_mean = ptr; ptr += 16;
    float *feat_std  = ptr; ptr += 16;
    float *W1 = ptr; ptr += 16 * 16;
    float *b1 = ptr; ptr += 16;
    float *W2 = ptr; ptr += 16 * 2;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute DFT cos/sin tables for bins 1..8, 64 samples
    float cos_tbl[8][64], sin_tbl[8][64];
    for (int k = 1; k <= 8; k++) {
        for (int n = 0; n < 64; n++) {
            double ang = -2.0 * M_PI * k * n / 64.0;
            cos_tbl[k-1][n] = (float)cos(ang);
            sin_tbl[k-1][n] = (float)sin(ang);
        }
    }

    float feats[16], hidden[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize to float[64]
        float seq[64];
        for (int j = 0; j < 64; j++) {
            seq[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }

        // Time-domain features (8)
        float mean = 0, sum_sq = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = seq[j];
            mean += v;
            sum_sq += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        mean /= 64.0f;
        float std = sqrtf(sum_sq / 64.0f - mean * mean);
        feats[0] = mean;
        feats[1] = std;
        feats[2] = maxv - minv;

        float diff1[63], abs_diff1_sum = 0, max_abs_diff1 = 0, diff1_sq_sum = 0;
        for (int j = 0; j < 63; j++) {
            float d1 = seq[j+1] - seq[j];
            diff1[j] = d1;
            float ad1 = fabsf(d1);
            abs_diff1_sum += ad1;
            diff1_sq_sum += d1 * d1;
            if (ad1 > max_abs_diff1) max_abs_diff1 = ad1;
        }
        float mean_abs_diff1 = abs_diff1_sum / 63.0f;
        float std_diff1 = sqrtf(diff1_sq_sum / 63.0f - (abs_diff1_sum / 63.0f) * (abs_diff1_sum / 63.0f));
        feats[3] = mean_abs_diff1;
        feats[4] = std_diff1;
        feats[5] = max_abs_diff1;

        float diff2[62], abs_diff2_sum = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = diff1[j+1] - diff1[j];
            diff2[j] = d2;
            abs_diff2_sum += fabsf(d2);
        }
        feats[6] = abs_diff2_sum / 62.0f;
        feats[7] = sum_sq;  // total power

        // DFT magnitudes bins 1..8 (8 features)
        for (int b = 0; b < 8; b++) {
            float re = 0, im = 0;
            for (int n = 0; n < 64; n++) {
                re += seq[n] * cos_tbl[b][n];
                im += seq[n] * sin_tbl[b][n];
            }
            feats[8 + b] = sqrtf(re * re + im * im);
        }

        // Standardize features
        for (int f = 0; f < 16; f++) {
            feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }

        // Hidden layer: ReLU(W1^T feats + b1)
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int f = 0; f < 16; f++) {
                sum += feats[f] * W1[f * 16 + h];
            }
            hidden[h] = sum > 0 ? sum : 0;
        }

        // Output logits
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) {
                sum += hidden[h] * W2[h * 2 + c];
            }
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```