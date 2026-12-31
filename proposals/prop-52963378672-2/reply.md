```hypothesis
Family: label-specfeat (spectral/statistical features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) in quantized sinusoids are
exactly the perturbations that hand-crafted time-series features capture well: moments,
differences, autocorrelations, and half-window splits. A linear model on ~20 features
is far cheaper than per-position lookup tables (label-linear) and captures cross-sample
interactions that a per-position linear model misses. The feature extractor is O(64)
with a tiny constant, so inference should be ~2-3k instructions/item.
Failure signal: If dev accuracy <= 0.9695 (label-linear) or instructions > 10k, the
feature set is insufficient or too costly.
```
```python
"""label-specfeat: statistical/spectral features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (23 per window): mean, std, range, max|diff1|, mean|diff1|, max|diff2|,
half-window means (2), half-window stds (2), autocorr at lags 1,2,3,4,8,16 (6),
zero-crossings, skewness, kurtosis, percentiles 25/50/75 (3), outlier fraction.
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs~100).
Weights file: magic(0x53464C31), nfeat, nclass, feature_mean[nfeat], feature_std[nfeat],
W[nclass][nfeat], b[nclass] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53464C31  # 'SFL1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, 23), dtype=np.float32)
    for i in range(n):
        xi = x[i]
        xc = xi - xi.mean()
        std = xi.std() + 1e-8
        # basic stats
        f = 0
        feats[i, f] = xi.mean(); f += 1
        feats[i, f] = std; f += 1
        feats[i, f] = xi.max() - xi.min(); f += 1
        # first differences
        d1 = np.diff(xi)
        ad1 = np.abs(d1)
        feats[i, f] = ad1.max(); f += 1
        feats[i, f] = ad1.mean(); f += 1
        # second differences
        d2 = np.diff(d1)
        feats[i, f] = np.abs(d2).max(); f += 1
        # half-window stats
        half = 32
        feats[i, f] = xi[:half].mean(); f += 1
        feats[i, f] = xi[half:].mean(); f += 1
        feats[i, f] = xi[:half].std(); f += 1
        feats[i, f] = xi[half:].std(); f += 1
        # autocorrelations
        xc_norm = xc / std
        for lag in (1, 2, 3, 4, 8, 16):
            if lag < d:
                feats[i, f] = np.dot(xc_norm[:-lag], xc_norm[lag:]) / (d - lag)
            else:
                feats[i, f] = 0.0
            f += 1
        # zero crossings
        feats[i, f] = np.sum((xc[:-1] * xc[1:]) < 0); f += 1
        # skewness, kurtosis
        z = xc / std
        feats[i, f] = np.mean(z**3); f += 1
        feats[i, f] = np.mean(z**4) - 3.0; f += 1
        # percentiles
        feats[i, f] = np.percentile(xi, 25); f += 1
        feats[i, f] = np.percentile(xi, 50); f += 1
        feats[i, f] = np.percentile(xi, 75); f += 1
        # outlier fraction
        feats[i, f] = np.mean(np.abs(xc) > 2 * std); f += 1
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = compute_features(X)  # (n, 23)
    n, k = Z.shape

    # Standardize features on training set
    fmean = Z.mean(axis=0)
    fstd = Z.std(axis=0) + 1e-8
    Z = (Z - fmean) / fstd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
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

    # Pack weights: magic, nfeat, nclass, fmean, fstd, W, b
    out = struct.pack("<3i", MAGIC, k, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-specfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x53464C31, nfeat, nclass
 *   float32 fmean[nfeat], fstd[nfeat]
 *   float32 W[nclass][nfeat] (row-major), b[nclass] */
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
    if (nw < 12 || hd[0] != 0x53464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat <= 0 || nclass <= 0 || nclass > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * nfeat * 2 + 4L * nclass * nfeat + 4L * nclass;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 3);
    const float *fstd  = fmean + nfeat;
    const float *W     = fstd  + nfeat;
    const float *b     = W     + (long)nclass * nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = (float *)malloc(sizeof(float) * nfeat);
    float *sc = (float *)malloc(sizeof(float) * nclass);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float and center
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        float mean = sum / 64.0f;

        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xi[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f) + 1e-8f;

        // Basic stats (features 0..6)
        z[0] = mean;
        z[1] = std;
        float minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] < minv) minv = xi[j];
            if (xi[j] > maxv) maxv = xi[j];
        }
        z[2] = maxv - minv;

        // First differences
        float max_d1 = 0, sum_d1 = 0;
        float d1[63];
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j+1] - (float)xi[j];
            d1[j] = d;
            float ad = fabsf(d);
            if (ad > max_d1) max_d1 = ad;
            sum_d1 += ad;
        }
        z[3] = max_d1;
        z[4] = sum_d1 / 63.0f;

        // Second differences
        float max_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = d1[j+1] - d1[j];
            float ad = fabsf(d);
            if (ad > max_d2) max_d2 = ad;
        }
        z[5] = max_d2;

        // Half-window stats
        float sum1 = 0, sum2 = 0, sumsq1 = 0, sumsq2 = 0;
        for (int j = 0; j < 32; j++) {
            float v = xi[j] - mean;
            sum1 += v; sumsq1 += v * v;
            v = xi[j+32] - mean;
            sum2 += v; sumsq2 += v * v;
        }
        z[6] = sum1 / 32.0f + mean;
        z[7] = sum2 / 32.0f + mean;
        z[8] = sqrtf(sumsq1 / 32.0f);
        z[9] = sqrtf(sumsq2 / 32.0f);

        // Autocorrelations at lags 1,2,3,4,8,16
        int lag_idx = 10;
        int lags[6] = {1,2,3,4,8,16};
        for (int li = 0; li < 6; li++) {
            int lag = lags[li];
            float ac = 0;
            if (lag < 64) {
                for (int j = 0; j < 64 - lag; j++) {
                    ac += ((float)xi[j] - mean) * ((float)xi[j+lag] - mean);
                }
                ac /= (64 - lag) * std * std;
            }
            z[lag_idx++] = ac;
        }

        // Zero crossings
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float a = xi[j] - mean;
            float b = xi[j+1] - mean;
            if (a * b < 0) zc++;
        }
        z[lag_idx++] = (float)zc;

        // Skewness, kurtosis
        float skew = 0, kurt = 0;
        for (int j = 0; j < 64; j++) {
            float zsc = ((float)xi[j] - mean) / std;
            float z2 = zsc * zsc;
            skew += zsc * z2;
            kurt += z2 * z2;
        }
        z[lag_idx++] = skew / 64.0f;
        z[lag_idx++] = kurt / 64.0f - 3.0f;

        // Percentiles (approximate via counting sort since only 256 values)
        int hist[256] = {0};
        for (int j = 0; j < 64; j++) hist[xi[j]]++;
        int cdf = 0;
        float p25 = 0, p50 = 0, p75 = 0;
        for (int v = 0; v < 256; v++) {
            cdf += hist[v];
            float frac = (float)cdf / 64.0f;
            if (p25 == 0 && frac >= 0.25f) p25 = (float)v;
            if (p50 == 0 && frac >= 0.50f) p50 = (float)v;
            if (p75 == 0 && frac >= 0.75f) p75 = (float)v;
        }
        z[lag_idx++] = p25;
        z[lag_idx++] = p50;
        z[lag_idx++] = p75;

        // Outlier fraction
        int outliers = 0;
        for (int j = 0; j < 64; j++) {
            if (fabsf(xi[j] - mean) > 2.0f * std) outliers++;
        }
        z[lag_idx++] = (float)outliers / 64.0f;

        // Standardize features
        for (int f = 0; f < nfeat; f++) {
            z[f] = (z[f] - fmean[f]) / fstd[f];
        }

        // Linear classification
        for (int c = 0; c < nclass; c++) {
            float s = b[c];
            for (int f = 0; f < nfeat; f++) s += z[f] * W[(long)c * nfeat + f];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < nclass; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```