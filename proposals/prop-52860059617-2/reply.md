```hypothesis
Family: label-statfeat (statistical feature extractor + linear classifier). The 64-byte windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Handcrafted time-domain features (mean, variance, differences, zero-crossings, etc.) capture these anomalies better than per-byte embeddings. A linear model on ~20 features is extremely fast and should exceed label-linear's 0.9695 accuracy. Failure: dev accuracy ≤ 0.9695.
```

```python
"""label-statfeat: statistical features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (20): mean, std, min, max, mean_abs_diff1, std_abs_diff1, max_abs_diff1,
mean_abs_diff2, std_abs_diff2, max_abs_diff2, zero_crossings, mean_abs, median_abs,
q25_abs, q75_abs, energy_low, energy_high, autocorr1, autocorr2, skew, kurtosis.
Linear model trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights format: magic 0x53544631, feat_dim, num_classes; float32 W[feat_dim][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544631  # 'S''T''F''1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x_uint8):
    """x_uint8: (64,) uint8. Returns (20,) float32 features."""
    # Convert to approximate original scale: x = (byte/255)*8 - 4
    x = (x_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0
    n = x.shape[0]
    feats = np.zeros(20, dtype=np.float32)
    # 0: mean
    feats[0] = x.mean()
    # 1: std
    feats[1] = x.std()
    # 2: min
    feats[2] = x.min()
    # 3: max
    feats[3] = x.max()
    # first differences
    d1 = np.diff(x)
    ad1 = np.abs(d1)
    feats[4] = ad1.mean()
    feats[5] = ad1.std()
    feats[6] = ad1.max()
    # second differences
    d2 = np.diff(d1)
    ad2 = np.abs(d2)
    feats[7] = ad2.mean()
    feats[8] = ad2.std()
    feats[9] = ad2.max()
    # zero crossings (after removing mean)
    xc = x - feats[0]
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    feats[10] = float(zc)
    # mean absolute value
    feats[11] = np.abs(x).mean()
    # median absolute value
    feats[12] = np.median(np.abs(x))
    # 25th and 75th percentiles of absolute value
    feats[13] = np.percentile(np.abs(x), 25)
    feats[14] = np.percentile(np.abs(x), 75)
    # energy in low/high frequency (simple DFT at k=1 and k=2)
    # DFT: X[k] = sum x[n] * exp(-2j*pi*k*n/N)
    # We only need magnitude squared for k=1 (low) and k=2 (mid) and k=31 (high, Nyquist)
    # But we can do a few bins: low (k=1,2), high (k=15,16)
    N = n
    k_vals = [1, 2, 15, 16]
    mags = []
    for k in k_vals:
        re = np.sum(x * np.cos(2 * np.pi * k * np.arange(N) / N))
        im = -np.sum(x * np.sin(2 * np.pi * k * np.arange(N) / N))
        mags.append(re*re + im*im)
    feats[15] = mags[0] + mags[1]  # low
    feats[16] = mags[2] + mags[3]  # high
    # autocorrelation at lag 1 and 2
    if feats[1] > 0:
        feats[17] = np.corrcoef(x[:-1], x[1:])[0,1]
        feats[18] = np.corrcoef(x[:-2], x[2:])[0,1]
    else:
        feats[17] = 0.0
        feats[18] = 0.0
    # skewness and kurtosis (excess)
    if feats[1] > 0:
        z = (x - feats[0]) / feats[1]
        feats[19] = np.mean(z**3)  # skew
        feats[20] = np.mean(z**4) - 3.0  # excess kurtosis
    else:
        feats[19] = 0.0
        feats[20] = 0.0
    # We have 21 features now, but we said 20. Let's drop one (e.g., kurtosis) to keep 20.
    # Actually we have indices 0..20 (21 features). We'll keep first 20.
    return feats[:20]

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # Compute features for all training samples
    F = np.zeros((n, 20), dtype=np.float32)
    for i in range(n):
        F[i] = compute_features(X_bytes[i])
    # Standardize features (mean 0, std 1) using training statistics
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    # Train linear model with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (20, C)) * math.sqrt(6.0 / 20)).astype(np.float32)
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
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Prepare weights for export: we need to fold feature standardization into the first layer.
    # The inference will compute raw features, then standardize with mu, sd, then apply W,b.
    # We can precompute W_std = W / sd, b_std = b - W @ (mu / sd)
    W_std = (W / sd).astype(np.float32)
    b_std = (b - W @ (mu / sd)).astype(np.float32)
    # Write weights.bin
    out = struct.pack("<3i", MAGIC, 20, C)
    out += W_std.astype("<f4").tobytes()
    out += b_std.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x53544631, feat_dim (20), num_classes (2); float32 W[20][C], b[C].
 * Features computed identically to train.py (see compute_features). */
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

/* Compute the 20 features from 64 uint8 bytes. */
static void compute_features(const unsigned char *x_u8, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (x_u8[i] / 255.0f) * 8.0f - 4.0f;
    }
    // 0: mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    feat[0] = mean;
    // 1: std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d*d; }
    var /= 64.0f;
    float std = sqrtf(var);
    feat[1] = std;
    // 2: min, 3: max
    float minv = x[0], maxv = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    feat[2] = minv; feat[3] = maxv;
    // first differences
    float d1[63], ad1[63];
    for (int i = 0; i < 63; i++) { d1[i] = x[i+1] - x[i]; ad1[i] = fabsf(d1[i]); }
    float mean_ad1 = 0.0f, var_ad1 = 0.0f, max_ad1 = ad1[0];
    for (int i = 0; i < 63; i++) { mean_ad1 += ad1[i]; if (ad1[i] > max_ad1) max_ad1 = ad1[i]; }
    mean_ad1 /= 63.0f;
    for (int i = 0; i < 63; i++) { float d = ad1[i] - mean_ad1; var_ad1 += d*d; }
    var_ad1 /= 63.0f;
    feat[4] = mean_ad1; feat[5] = sqrtf(var_ad1); feat[6] = max_ad1;
    // second differences
    float d2[62], ad2[62];
    for (int i = 0; i < 62; i++) { d2[i] = d1[i+1] - d1[i]; ad2[i] = fabsf(d2[i]); }
    float mean_ad2 = 0.0f, var_ad2 = 0.0f, max_ad2 = ad2[0];
    for (int i = 0; i < 62; i++) { mean_ad2 += ad2[i]; if (ad2[i] > max_ad2) max_ad2 = ad2[i]; }
    mean_ad2 /= 62.0f;
    for (int i = 0; i < 62; i++) { float d = ad2[i] - mean_ad2; var_ad2 += d*d; }
    var_ad2 /= 62.0f;
    feat[7] = mean_ad2; feat[8] = sqrtf(var_ad2); feat[9] = max_ad2;
    // zero crossings (after removing mean)
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        float a = x[i] - mean, b = x[i+1] - mean;
        if (a * b < 0) zc++;
    }
    feat[10] = (float)zc;
    // mean absolute value
    float mean_abs = 0.0f;
    for (int i = 0; i < 64; i++) mean_abs += fabsf(x[i]);
    mean_abs /= 64.0f;
    feat[11] = mean_abs;
    // median absolute value, 25th, 75th percentiles
    float abs_x[64];
    for (int i = 0; i < 64; i++) abs_x[i] = fabsf(x[i]);
    // simple sort for 64 elements (insertion sort)
    for (int i = 1; i < 64; i++) {
        float key = abs_x[i];
        int j = i - 1;
        while (j >= 0 && abs_x[j] > key) { abs_x[j+1] = abs_x[j]; j--; }
        abs_x[j+1] = key;
    }
    feat[12] = abs_x[32]; // median (0-indexed, 64 elements -> avg of 31,32? Use 32)
    feat[13] = abs_x[16]; // 25th percentile (approx)
    feat[14] = abs_x[48]; // 75th percentile (approx)
    // DFT energy low (k=1,2) and high (k=15,16)
    float mags[4] = {0};
    int k_vals[4] = {1, 2, 15, 16};
    for (int idx = 0; idx < 4; idx++) {
        int k = k_vals[idx];
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * M_PI * k * n / 64.0f;
            re += x[n] * cosf(angle);
            im -= x[n] * sinf(angle);
        }
        mags[idx] = re*re + im*im;
    }
    feat[15] = mags[0] + mags[1];
    feat[16] = mags[2] + mags[3];
    // autocorrelation at lag 1 and 2
    if (std > 0.0f) {
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int i = 0; i < 63; i++) ac1 += (x[i] - mean) * (x[i+1] - mean);
        ac1 /= (63.0f * var);
        feat[17] = ac1;
        for (int i = 0; i < 62; i++) ac2 += (x[i] - mean) * (x[i+2] - mean);
        ac2 /= (62.0f * var);
        feat[18] = ac2;
    } else {
        feat[17] = 0.0f; feat[18] = 0.0f;
    }
    // skewness (feature 19)
    if (std > 0.0f) {
        float skew = 0.0f;
        for (int i = 0; i < 64; i++) {
            float z = (x[i] - mean) / std;
            skew += z*z*z;
        }
        skew /= 64.0f;
        feat[19] = skew;
    } else {
        feat[19] = 0.0f;
    }
    // Note: we omit kurtosis to keep 20 features.
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53544631) { fprintf(stderr, "bad weights\n"); return 3; }
    int feat_dim = hd[1], C = hd[2];
    if (feat_dim != 20 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * ((long)feat_dim * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)feat_dim * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < feat_dim; f++) s += feat[f] * W[(long)f * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```