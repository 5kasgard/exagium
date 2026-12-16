```hypothesis
Family: label-statfeat (statistical feature extraction + linear model).
Why: Anomalies (spikes, level shifts, frequency changes) manifest as distinct changes in simple statistics (mean, variance, zero‑crossings, differences). A linear model on 12 handcrafted features captures these with minimal compute.
Failure: If dev accuracy ≤ label‑linear, or if feature extraction cost exceeds label‑linear’s per‑item cost.
```

```python
"""label-statfeat: statistical features + linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (12): mean, std, min, max, range, zero_crossings, mean_diff, std_diff,
max_diff, min_diff, autocorr_lag1, high_freq_energy.
Linear model (C=2) trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=100).
Weights format: magic(0x5354464C), F, C, feature_means[F], feature_stds[F], W[F*C], b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 12  # number of features
MAGIC = 0x5354464C  # 'STFL'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_uint8):
    """X_uint8: (n, 64) uint8 -> (n, F) float32"""
    # dequantize: (x+4)/8*255 = byte  => x = byte/255*8 - 4
    X = (X_uint8.astype(np.float32) * (8.0/255.0)) - 4.0
    n = X.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:,0] = X.mean(axis=1)
    # 1: std
    feats[:,1] = X.std(axis=1)
    # 2: min
    feats[:,2] = X.min(axis=1)
    # 3: max
    feats[:,3] = X.max(axis=1)
    # 4: range
    feats[:,4] = feats[:,3] - feats[:,2]
    # 5: zero crossings (sign changes)
    signs = np.sign(X)
    signs[signs == 0] = 1  # treat exact zero as positive
    feats[:,5] = np.sum(signs[:,1:] != signs[:,:-1], axis=1)
    # first differences
    diff = X[:,1:] - X[:,:-1]
    # 6: mean_diff
    feats[:,6] = diff.mean(axis=1)
    # 7: std_diff
    feats[:,7] = diff.std(axis=1)
    # 8: max_diff
    feats[:,8] = diff.max(axis=1)
    # 9: min_diff
    feats[:,9] = diff.min(axis=1)
    # 10: autocorr_lag1
    x1 = X[:,:-1]; x2 = X[:,1:]
    mean1 = x1.mean(axis=1, keepdims=True)
    mean2 = x2.mean(axis=1, keepdims=True)
    std1 = x1.std(axis=1, keepdims=True)
    std2 = x2.std(axis=1, keepdims=True)
    cov = ((x1 - mean1) * (x2 - mean2)).mean(axis=1)
    feats[:,10] = cov / (std1.squeeze() * std2.squeeze() + 1e-8)
    # 11: high frequency energy (sum of squared second differences)
    diff2 = X[:,2:] - 2*X[:,1:-1] + X[:,:-2]
    feats[:,11] = np.sum(diff2**2, axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    # load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    # extract features
    Z = extract_features(X_bytes)  # (n, F)
    n, F_ = Z.shape
    assert F_ == F
    # normalize features (z-score)
    rng = np.random.default_rng(SEED)
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-8
    Z = (Z - feat_mean) / feat_std
    # linear model: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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
    # pack weights
    out = struct.pack("<3I", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output record: 1 byte (class 0/1).
 * Weights format: magic(0x5354464C), F, C, mean[F], std[F], W[F*C], b[C] (float32 LE). */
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

/* compute 12 features from 64 uint8 samples into float feats[12] */
static void compute_features(const unsigned char *sample, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = sample[i] * (8.0f/255.0f) - 4.0f;
    }
    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    feats[0] = mean;
    // 1: std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d*d; }
    feats[1] = sqrtf(var / 64.0f);
    // 2: min, 3: max
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    feats[2] = mn; feats[3] = mx;
    // 4: range
    feats[4] = mx - mn;
    // 5: zero crossings
    int crossings = 0;
    int prev_sign = (x[0] >= 0.0f) ? 1 : -1;
    for (int i = 1; i < 64; i++) {
        int sign = (x[i] >= 0.0f) ? 1 : -1;
        if (sign != prev_sign) crossings++;
        prev_sign = sign;
    }
    feats[5] = (float)crossings;
    // first differences
    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = x[i+1] - x[i];
    // 6: mean_diff
    float sum_diff = 0.0f;
    for (int i = 0; i < 63; i++) sum_diff += diff[i];
    feats[6] = sum_diff / 63.0f;
    // 7: std_diff
    float mean_diff = feats[6];
    float var_diff = 0.0f;
    for (int i = 0; i < 63; i++) { float d = diff[i] - mean_diff; var_diff += d*d; }
    feats[7] = sqrtf(var_diff / 63.0f);
    // 8: max_diff, 9: min_diff
    float max_diff = diff[0], min_diff = diff[0];
    for (int i = 1; i < 63; i++) { if (diff[i] > max_diff) max_diff = diff[i]; if (diff[i] < min_diff) min_diff = diff[i]; }
    feats[8] = max_diff; feats[9] = min_diff;
    // 10: autocorr_lag1
    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < 63; i++) { mean1 += x[i]; mean2 += x[i+1]; }
    mean1 /= 63.0f; mean2 /= 63.0f;
    float std1 = 0.0f, std2 = 0.0f, cov = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d1 = x[i] - mean1;
        float d2 = x[i+1] - mean2;
        std1 += d1*d1;
        std2 += d2*d2;
        cov += d1*d2;
    }
    std1 = sqrtf(std1 / 63.0f);
    std2 = sqrtf(std2 / 63.0f);
    cov /= 63.0f;
    feats[10] = (std1*std2 > 1e-8f) ? cov / (std1*std2) : 0.0f;
    // 11: high_freq_energy (sum of squared second differences)
    float energy = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = x[i+2] - 2.0f*x[i+1] + x[i];
        energy += d2*d2;
    }
    feats[11] = energy;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t*)wb;
    if (hdr[0] != 0x5354464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t F = hdr[1], C = hdr[2];
    if (F != 12 || C != 2) { fprintf(stderr, "unexpected F=%u C=%u\n", F, C); return 3; }
    long expected = 12 + 4L*(F + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float*)(wb + 12);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[12], norm_feats[12], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) {
            norm_feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += norm_feats[j] * W[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```