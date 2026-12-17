```hypothesis
Family: label-dft-linear. The anomalies (spike, level shift, frequency change) in sinusoidal signals produce clear signatures in the frequency domain and in low-order temporal differences. A linear model on a small fixed set of DFT coefficients (real/imag) plus a handful of time-domain statistics (mean, variance, range, mean absolute first difference) should capture these signatures more efficiently than per-byte z-scored logistic regression. If dev accuracy does not exceed label-linear, or if inference cost per item is higher due to the DFT computation, the family fails its goal.
```

```python
"""label-dft-linear: DFT features + linear classifier for anomaly detection.
Features: DFT real/imag for bins 0..15 (31 features) + mean, variance, max-min, mean|diff| (4 features) = 35 features.
Train: standardize features, then logistic regression with Adam (same hyperparams as label-linear).
Export: magic, feature_dim, classes, feature_means, feature_stds, weights[feat_dim, classes], bias[classes]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
DFT_BINS = 16  # 0..15 inclusive
FEAT_DIM = 1 + 2*(DFT_BINS-1) + 4  # 31 + 4 = 35
MAGIC = 0x4446544C  # "DFTL" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255  =>  x = (byte/255)*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n, 64) float32
    feats = np.empty((n, FEAT_DIM), dtype=np.float32)
    # DFT using numpy FFT for training (exact match not required, but we'll replicate in C with precomputed tables)
    # We'll compute DFT manually to have exact coefficients for C.
    # Precompute cos/sin tables for bins 0..15
    N = 64
    cos_table = np.zeros((DFT_BINS, N), dtype=np.float32)
    sin_table = np.zeros((DFT_BINS, N), dtype=np.float32)
    for k in range(DFT_BINS):
        for t in range(N):
            angle = 2.0 * math.pi * k * t / N
            cos_table[k, t] = math.cos(angle)
            sin_table[k, t] = -math.sin(angle)  # numpy fft uses exp(-2j pi k n / N)
    # Compute DFT features
    for i in range(n):
        x = X[i]
        f_idx = 0
        # Bin 0: real only (DC)
        feats[i, f_idx] = np.dot(cos_table[0], x)
        f_idx += 1
        # Bins 1..15: real and imag
        for k in range(1, DFT_BINS):
            feats[i, f_idx] = np.dot(cos_table[k], x)
            f_idx += 1
            feats[i, f_idx] = np.dot(sin_table[k], x)
            f_idx += 1
        # Time-domain features
        feats[i, f_idx] = x.mean()
        f_idx += 1
        feats[i, f_idx] = x.var()
        f_idx += 1
        feats[i, f_idx] = x.max() - x.min()
        f_idx += 1
        diff = np.abs(np.diff(x))
        feats[i, f_idx] = diff.mean()
    return feats, cos_table, sin_table


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    feats, cos_table, sin_table = compute_features(X_bytes)
    n, d = feats.shape
    assert d == FEAT_DIM

    # Standardize features
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std
    Z = Z.astype(np.float32)

    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, feat_dim, classes, feat_mean, feat_std, W, b
    out = struct.pack("<3i", MAGIC, FEAT_DIM, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dft-linear inference: ./infer weights.bin in.rec N
 * Features: DFT bins 0..15 (real/imag) + mean, var, range, mean|diff| = 35 features.
 * Linear classifier on standardized features. */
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
    int FEAT_DIM = hd[1], C = hd[2];
    if (C != 2 || FEAT_DIM != 35) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * FEAT_DIM * 2 + 4L * FEAT_DIM * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(wb + 12);
    const float *feat_std  = feat_mean + FEAT_DIM;
    const float *W = feat_std + FEAT_DIM;
    const float *b = W + (long)FEAT_DIM * C;

    // Precompute DFT cos/sin tables for bins 0..15, length 64
    const int DFT_BINS = 16;
    const int N_SAMP = 64;
    float cos_table[DFT_BINS][N_SAMP];
    float sin_table[DFT_BINS][N_SAMP];
    for (int k = 0; k < DFT_BINS; k++) {
        for (int t = 0; t < N_SAMP; t++) {
            double angle = 2.0 * M_PI * k * t / N_SAMP;
            cos_table[k][t] = cos(angle);
            sin_table[k][t] = -sin(angle);  // matches numpy fft sign convention
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[FEAT_DIM];
    float scores[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N_SAMP) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N_SAMP); return 3; }

        // Dequantize: (byte/255)*8 - 4
        float samp[N_SAMP];
        for (int t = 0; t < N_SAMP; t++) {
            samp[t] = (xi[t] / 255.0f) * 8.0f - 4.0f;
        }

        int f = 0;
        // DFT features
        // Bin 0 (DC)
        float sum = 0.0f;
        for (int t = 0; t < N_SAMP; t++) sum += samp[t];  // cos_table[0][t] == 1
        feat[f++] = sum;
        // Bins 1..15
        for (int bin = 1; bin < DFT_BINS; bin++) {
            float re = 0.0f, im = 0.0f;
            for (int t = 0; t < N_SAMP; t++) {
                re += samp[t] * cos_table[bin][t];
                im += samp[t] * sin_table[bin][t];
            }
            feat[f++] = re;
            feat[f++] = im;
        }
        // Time-domain features
        float mean = feat[0] / N_SAMP;  // DC / N
        feat[f++] = mean;

        float var = 0.0f, mx = samp[0], mn = samp[0];
        for (int t = 0; t < N_SAMP; t++) {
            float d = samp[t] - mean;
            var += d * d;
            if (samp[t] > mx) mx = samp[t];
            if (samp[t] < mn) mn = samp[t];
        }
        var /= N_SAMP;
        feat[f++] = var;
        feat[f++] = mx - mn;

        float mad = 0.0f;
        for (int t = 1; t < N_SAMP; t++) {
            mad += fabsf(samp[t] - samp[t-1]);
        }
        mad /= (N_SAMP - 1);
        feat[f++] = mad;

        // Standardize and classify
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < FEAT_DIM; j++) {
            float z = (feat[j] - feat_mean[j]) / feat_std[j];
            for (int c = 0; c < C; c++) scores[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```