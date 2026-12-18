```hypothesis
Family: label-feat-linear. Computes 16 handcrafted time-series features (mean, std, min, max, first/second difference stats, zero-crossing rate, autocorrelation lags 1-2, energy, skewness, kurtosis, peak/valley counts) and trains a linear classifier. These features directly capture the injected anomalies (spikes, level shifts, frequency changes) that per-byte linear models miss. If dev accuracy does not beat label-linear, the anomalies are either not well summarized by these statistics or the per-byte model already captures sufficient information.
```
```python
"""Feature-based linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes 16 fixed time-series features per 64-byte window, normalizes them,
trains a linear classifier (logistic regression) with Adam + L2.
Exports: magic 0x54414546, F, C, mean[F], std[F], W[F*C], bias[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8 array length 64
    xf = x.astype(np.float32)
    feats = np.empty(F, dtype=np.float32)
    # 0: mean
    feats[0] = xf.mean()
    # 1: std
    feats[1] = xf.std()
    # 2: min, 3: max
    feats[2] = xf.min()
    feats[3] = xf.max()
    # 4: mean abs first diff, 5: max abs first diff
    diff1 = np.abs(np.diff(xf))
    feats[4] = diff1.mean()
    feats[5] = diff1.max()
    # 6: mean abs second diff, 7: max abs second diff
    diff2 = np.abs(np.diff(xf, n=2))
    feats[6] = diff2.mean()
    feats[7] = diff2.max()
    # 8: zero crossing rate
    xc = xf - feats[0]
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    feats[8] = zc / 63.0
    # 9: autocorr lag 1, 10: autocorr lag 2
    if feats[1] > 0:
        feats[9] = np.corrcoef(xc[:-1], xc[1:])[0,1]
        feats[10] = np.corrcoef(xc[:-2], xc[2:])[0,1]
    else:
        feats[9] = 0.0
        feats[10] = 0.0
    # 11: energy (sum of squares)
    feats[11] = np.sum(xf * xf)
    # 12: skewness, 13: kurtosis
    if feats[1] > 0:
        z = xc / feats[1]
        feats[12] = np.mean(z**3)
        feats[13] = np.mean(z**4) - 3.0
    else:
        feats[12] = 0.0
        feats[13] = 0.0
    # 14: peaks, 15: valleys
    feats[14] = float(((xf[1:-1] > xf[:-2]) & (xf[1:-1] > xf[2:])).sum())
    feats[15] = float(((xf[1:-1] < xf[:-2]) & (xf[1:-1] < xf[2:])).sum())
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Compute features
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_raw[i])

    # Normalize features
    mean = X_feat.mean(axis=0)
    std = X_feat.std(axis=0)
    std[std == 0] = 1.0
    X = (X_feat - mean) / std

    # Linear model (H=0)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, C, mean[F], std[F], W[F*C], bias[C]
    magic = 0x54414546  # "FEAT"
    out = struct.pack("<3i", magic, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Feature-based linear model for anomaly detection: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0 or 1). */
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
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    float mean = sum / 64.0f;
    feat[0] = mean;

    // std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float std = sqrtf(var);
    feat[1] = std;

    // min, max
    float minv = xf[0], maxv = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < minv) minv = xf[i];
        if (xf[i] > maxv) maxv = xf[i];
    }
    feat[2] = minv;
    feat[3] = maxv;

    // first differences
    float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(xf[i] - xf[i-1]);
        sum_abs_diff1 += d;
        if (d > max_abs_diff1) max_abs_diff1 = d;
    }
    feat[4] = sum_abs_diff1 / 63.0f;
    feat[5] = max_abs_diff1;

    // second differences
    float sum_abs_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d = fabsf(xf[i] - 2.0f * xf[i-1] + xf[i-2]);
        sum_abs_diff2 += d;
        if (d > max_abs_diff2) max_abs_diff2 = d;
    }
    feat[6] = sum_abs_diff2 / 62.0f;
    feat[7] = max_abs_diff2;

    // zero crossing rate
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        float a = xf[i] - mean;
        float b = xf[i+1] - mean;
        if (a * b < 0.0f) zero_cross++;
    }
    feat[8] = (float)zero_cross / 63.0f;

    // autocorrelation lag 1 and 2
    if (std > 0.0f) {
        float cov1 = 0.0f, cov2 = 0.0f;
        for (int i = 0; i < 63; i++) cov1 += (xf[i] - mean) * (xf[i+1] - mean);
        for (int i = 0; i < 62; i++) cov2 += (xf[i] - mean) * (xf[i+2] - mean);
        float var_sum = var * 64.0f;
        feat[9] = cov1 / var_sum;
        feat[10] = cov2 / var_sum;
    } else {
        feat[9] = 0.0f;
        feat[10] = 0.0f;
    }

    // energy
    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += xf[i] * xf[i];
    feat[11] = energy;

    // skewness, kurtosis
    if (std > 0.0f) {
        float skew_sum = 0.0f, kurt_sum = 0.0f;
        for (int i = 0; i < 64; i++) {
            float z = (xf[i] - mean) / std;
            float z2 = z * z;
            skew_sum += z2 * z;
            kurt_sum += z2 * z2;
        }
        feat[12] = skew_sum / 64.0f;
        feat[13] = kurt_sum / 64.0f - 3.0f;
    } else {
        feat[12] = 0.0f;
        feat[13] = 0.0f;
    }

    // peaks, valleys
    int peaks = 0, valleys = 0;
    for (int i = 1; i < 63; i++) {
        if (xf[i] > xf[i-1] && xf[i] > xf[i+1]) peaks++;
        if (xf[i] < xf[i-1] && xf[i] < xf[i+1]) valleys++;
    }
    feat[14] = (float)peaks;
    feat[15] = (float)valleys;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    // Validate header
    if (nw < 12 || hd[0] != 0x54414546) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad weights dimensions\n"); return 3; }

    // Expected size: 12 + 4*F*2 + 4*F*C + 4*C
    long expected = 12L + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *bias = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], norm[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int f = 0; f < F; f++) norm[f] = (feat[f] - mean[f]) / std[f];

        for (int c = 0; c < C; c++) score[c] = bias[c];
        for (int f = 0; f < F; f++) {
            float nf = norm[f];
            for (int c = 0; c < C; c++) score[c] += nf * W[(long)f * C + c];
        }

        unsigned char best = 0;
        if (score[1] > score[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```