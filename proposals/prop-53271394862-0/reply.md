```hypothesis
Family: label-temporal. Handcrafted temporal features (mean, std, range, max diff, zero-crossings, autocorrelations, half-window mean diff, peak/valley counts) capture the three anomaly types (spike, level shift, frequency change) better than per-byte linear models. A linear classifier on these 13 features should exceed label-linear accuracy with minimal inference cost (≈13 multiply-adds per item). If dev accuracy does not beat label-linear, the features are insufficient and a learned temporal model (e.g., 1D CNN) is needed.
```

```python
"""label-temporal: temporal features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 0.01, 1e-4, 64, 200
N_FEATURES = 13
MAGIC = 0x414E4F4D  # "ANOM" in little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(rec_bytes):
    """rec_bytes: 64 bytes. Return list of 13 float32 features."""
    x = np.frombuffer(rec_bytes, dtype=np.uint8).astype(np.float32)
    n = len(x)
    assert n == 64
    mean = x.mean()
    std = x.std() + 1e-8
    rng = x.max() - x.min()
    diff = x[1:] - x[:-1]
    abs_diff = np.abs(diff)
    max_abs_diff = abs_diff.max()
    mean_abs_diff = abs_diff.mean()
    # zero crossings of (x - mean)
    centered = x - mean
    zero_cross = np.sum(centered[:-1] * centered[1:] < 0)
    # autocorrelations
    denom = np.sum(centered ** 2) + 1e-8
    ac1 = np.sum(centered[:-1] * centered[1:]) / denom
    ac2 = np.sum(centered[:-2] * centered[2:]) / denom
    ac3 = np.sum(centered[:-3] * centered[3:]) / denom
    # high-frequency energy
    energy_high = np.mean(diff ** 2)
    # half-window mean difference
    half = n // 2
    mean_diff_halves = x[:half].mean() - x[half:].mean()
    # peaks and valleys
    peaks = np.sum((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]))
    valleys = np.sum((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:]))
    return [
        mean, std, rng, max_abs_diff, mean_abs_diff,
        float(zero_cross), ac1, ac2, ac3,
        energy_high, mean_diff_halves,
        float(peaks), float(valleys)
    ]


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)
    # extract features
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)
    for i, rec in enumerate(X_bytes):
        feats[i] = extract_features(rec)
    # normalize features
    mean_feat = feats.mean(axis=0)
    std_feat = feats.std(axis=0)
    std_feat[std_feat == 0] = 1.0
    feats_norm = (feats - mean_feat) / std_feat
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, N_FEATURES).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = 0.0, 0.0
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = feats_norm[idx], y[idx]
            # forward
            logits = Xb @ w + b
            # stable sigmoid
            p = 1.0 / (1.0 + np.exp(-logits))
            # gradient
            grad = p - yb
            gw = (Xb.T @ grad) / len(yb) + L2 * w
            gb = grad.mean()
            # Adam update
            t += 1
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            m_b = 0.9 * m_b + 0.1 * gb
            v_b = 0.999 * v_b + 0.001 * gb * gb
            m_w_hat = m_w / (1 - 0.9 ** t)
            v_w_hat = v_w / (1 - 0.999 ** t)
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)
    # pack weights.bin
    # magic, n_features, n_classes, mean_feat, std_feat, w, b
    out = struct.pack("<3i", MAGIC, N_FEATURES, 2)
    out += mean_feat.astype("<f4").tobytes()
    out += std_feat.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal inference: ./infer weights.bin in.rec N */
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

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += f[i];
    mean /= 64.0f;
    float std = 0.0f;
    for (int i = 0; i < 64; i++) { float d = f[i] - mean; std += d * d; }
    std = sqrtf(std / 64.0f) + 1e-8f;
    float mn = f[0], mx = f[0];
    for (int i = 1; i < 64; i++) { if (f[i] < mn) mn = f[i]; if (f[i] > mx) mx = f[i]; }
    float range = mx - mn;
    float max_abs_diff = 0.0f, mean_abs_diff = 0.0f;
    float centered[64];
    for (int i = 0; i < 64; i++) centered[i] = f[i] - mean;
    for (int i = 0; i < 63; i++) {
        float diff = f[i+1] - f[i];
        float ad = fabsf(diff);
        if (ad > max_abs_diff) max_abs_diff = ad;
        mean_abs_diff += ad;
    }
    mean_abs_diff /= 63.0f;
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) if (centered[i] * centered[i+1] < 0.0f) zero_cross++;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += centered[i] * centered[i];
    denom += 1e-8f;
    float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += centered[i] * centered[i+1];
    for (int i = 0; i < 62; i++) ac2 += centered[i] * centered[i+2];
    for (int i = 0; i < 61; i++) ac3 += centered[i] * centered[i+3];
    ac1 /= denom; ac2 /= denom; ac3 /= denom;
    float energy_high = 0.0f;
    for (int i = 0; i < 63; i++) {
        float diff = f[i+1] - f[i];
        energy_high += diff * diff;
    }
    energy_high /= 63.0f;
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += f[i];
    for (int i = 32; i < 64; i++) mean_second += f[i];
    mean_first /= 32.0f; mean_second /= 32.0f;
    float mean_diff_halves = mean_first - mean_second;
    int peaks = 0, valleys = 0;
    for (int i = 1; i < 63; i++) {
        if (f[i] > f[i-1] && f[i] > f[i+1]) peaks++;
        if (f[i] < f[i-1] && f[i] < f[i+1]) valleys++;
    }
    feat[0] = mean; feat[1] = std; feat[2] = range;
    feat[3] = max_abs_diff; feat[4] = mean_abs_diff;
    feat[5] = (float)zero_cross; feat[6] = ac1; feat[7] = ac2; feat[8] = ac3;
    feat[9] = energy_high; feat[10] = mean_diff_halves;
    feat[11] = (float)peaks; feat[12] = (float)valleys;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_features = (int)hdr[1];
    int n_classes = (int)hdr[2];
    if (n_features != 13 || n_classes != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + (long)n_features * 4 * 3 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean_feat = (float *)(wb + 12);
    float *std_feat = mean_feat + n_features;
    float *w = std_feat + n_features;
    float b = w[n_features];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[13];
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        float score = b;
        for (int j = 0; j < n_features; j++) {
            float norm = (feat[j] - mean_feat[j]) / std_feat[j];
            score += norm * w[j];
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```