```hypothesis
Statistical features capturing spike, level-shift, and frequency-change anomalies in 64-sample sinusoids will outperform per-position byte histograms (label-linear) with far fewer parameters, yielding higher dev accuracy at lower inference cost. Failure would show if hand-crafted features miss subtle anomaly patterns that per-position histograms catch.
```
```python
"""statfeat: Statistical feature extractor + logistic regression for anomaly detection.
Features: 32 time-domain statistics (moments, differences, autocorr, quantiles) computed from
the 64-byte quantized signal. Trains L2-regularized logistic regression with Adam.
Weights: magic(0x53544631), nfeat, nclass, feat_mean[nfeat], feat_std[nfeat], W[nfeat][nclass], b[nclass]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT = 32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x_bytes):
    """x_bytes: (64,) uint8 -> (32,) float32 features."""
    x = (x_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # inverse quantization
    n = len(x)
    feats = np.zeros(NFEAT, np.float32)

    # Basic moments
    mu = x.mean()
    sd = x.std() + 1e-8
    feats[0] = mu
    feats[1] = sd
    feats[2] = x.min()
    feats[3] = x.max()
    feats[4] = x.max() - x.min()  # range

    # First differences
    dx = np.diff(x)
    feats[5] = dx.mean()
    feats[6] = dx.std()
    feats[7] = dx.max()
    feats[8] = dx.min()
    feats[9] = np.abs(dx).max()

    # Second differences
    d2x = np.diff(dx)
    feats[10] = d2x.mean()
    feats[11] = d2x.std()
    feats[12] = np.abs(d2x).max()

    # Half-split stats (level shift)
    half = n // 2
    feats[13] = x[:half].mean()
    feats[14] = x[half:].mean()
    feats[15] = x[:half].std()
    feats[16] = x[half:].std()

    # Autocorrelation at lags 1,2,4
    xc = x - mu
    var = np.dot(xc, xc)
    for lag, idx in [(1, 17), (2, 18), (4, 19)]:
        if lag < n:
            feats[idx] = np.dot(xc[:-lag], xc[lag:]) / var
        else:
            feats[idx] = 0.0

    # Zero-crossing rate on centered signal
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    feats[20] = zc / (n - 1)

    # Outlier counts (>2sd)
    feats[21] = np.sum(x > mu + 2 * sd)
    feats[22] = np.sum(x < mu - 2 * sd)

    # Skewness and kurtosis
    z = xc / sd
    feats[23] = np.mean(z ** 3)
    feats[24] = np.mean(z ** 4) - 3.0  # excess kurtosis

    # Energy
    feats[25] = np.mean(x ** 2)

    # Histogram-based (16 bins)
    hist, _ = np.histogram(x, bins=16, range=(-4, 4), density=True)
    hist = hist + 1e-8
    feats[26] = -np.sum(hist * np.log(hist))  # entropy

    # Approximate median and IQR via histogram cumsum
    cdf = np.cumsum(hist) / hist.sum()
    bin_edges = np.linspace(-4, 4, 17)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    feats[27] = np.interp(0.5, cdf, centers)
    feats[28] = np.interp(0.75, cdf, centers) - np.interp(0.25, cdf, centers)

    # Median-based range
    feats[29] = x.max() - feats[27]
    feats[30] = feats[27] - x.min()

    # Spike prominence: max |dx| / std(dx)
    feats[31] = feats[9] / (feats[6] + 1e-8)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X_bytes = np.frombuffer(b"".join(train_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Extract features
    Z = np.stack([extract_features(X_bytes[i]) for i in range(n)]).astype(np.float32)

    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-8
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    k = NFEAT
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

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
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, nfeat, nclass, feat_mean, feat_std, W, b
    magic = 0x53544631  # 'S''T''F''1'
    out = struct.pack("<3i", magic, NFEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statfeat infer: ./infer weights.bin in.rec N
 * Extracts 32 statistical features from 64-byte record, normalizes, applies logistic regression. */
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

/* Compute 32 features from 64 bytes. Matches Python extract_features exactly. */
static void compute_features(const unsigned char *xb, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (xb[i] / 255.0f) * 8.0f - 4.0f;

    float mu = 0, sd = 0, xmin = x[0], xmax = x[0];
    for (int i = 0; i < 64; i++) { mu += x[i]; if (x[i] < xmin) xmin = x[i]; if (x[i] > xmax) xmax = x[i]; }
    mu /= 64.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mu; sd += d * d; }
    sd = sqrtf(sd / 64.0f) + 1e-8f;

    feats[0] = mu;
    feats[1] = sd;
    feats[2] = xmin;
    feats[3] = xmax;
    feats[4] = xmax - xmin;

    float dx[63];
    for (int i = 0; i < 63; i++) dx[i] = x[i+1] - x[i];
    float dx_mu = 0, dx_sd = 0, dx_max = dx[0], dx_min = dx[0], dx_maxabs = fabsf(dx[0]);
    for (int i = 0; i < 63; i++) {
        dx_mu += dx[i];
        if (dx[i] > dx_max) dx_max = dx[i];
        if (dx[i] < dx_min) dx_min = dx[i];
        float adx = fabsf(dx[i]);
        if (adx > dx_maxabs) dx_maxabs = adx;
    }
    dx_mu /= 63.0f;
    for (int i = 0; i < 63; i++) { float d = dx[i] - dx_mu; dx_sd += d * d; }
    dx_sd = sqrtf(dx_sd / 63.0f);

    feats[5] = dx_mu;
    feats[6] = dx_sd;
    feats[7] = dx_max;
    feats[8] = dx_min;
    feats[9] = dx_maxabs;

    float d2x[62];
    for (int i = 0; i < 62; i++) d2x[i] = dx[i+1] - dx[i];
    float d2x_mu = 0, d2x_sd = 0, d2x_maxabs = fabsf(d2x[0]);
    for (int i = 0; i < 62; i++) {
        d2x_mu += d2x[i];
        float ad2x = fabsf(d2x[i]);
        if (ad2x > d2x_maxabs) d2x_maxabs = ad2x;
    }
    d2x_mu /= 62.0f;
    for (int i = 0; i < 62; i++) { float d = d2x[i] - d2x_mu; d2x_sd += d * d; }
    d2x_sd = sqrtf(d2x_sd / 62.0f);

    feats[10] = d2x_mu;
    feats[11] = d2x_sd;
    feats[12] = d2x_maxabs;

    int half = 32;
    float mu1 = 0, mu2 = 0, sd1 = 0, sd2 = 0;
    for (int i = 0; i < half; i++) mu1 += x[i];
    for (int i = half; i < 64; i++) mu2 += x[i];
    mu1 /= half; mu2 /= (64 - half);
    for (int i = 0; i < half; i++) { float d = x[i] - mu1; sd1 += d * d; }
    for (int i = half; i < 64; i++) { float d = x[i] - mu2; sd2 += d * d; }
    sd1 = sqrtf(sd1 / half); sd2 = sqrtf(sd2 / (64 - half));
    feats[13] = mu1; feats[14] = mu2; feats[15] = sd1; feats[16] = sd2;

    float xc[64], var = 0;
    for (int i = 0; i < 64; i++) { xc[i] = x[i] - mu; var += xc[i] * xc[i]; }
    for (int li = 0; li < 3; li++) {
        int lag = (li == 0) ? 1 : (li == 1 ? 2 : 4);
        float ac = 0;
        if (lag < 64) {
            for (int i = 0; i < 64 - lag; i++) ac += xc[i] * xc[i + lag];
            ac /= var;
        }
        feats[17 + li] = ac;
    }

    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0) zc++;
    feats[20] = zc / 63.0f;

    int cnt_hi = 0, cnt_lo = 0;
    float threshold_hi = mu + 2 * sd, threshold_lo = mu - 2 * sd;
    for (int i = 0; i < 64; i++) {
        if (x[i] > threshold_hi) cnt_hi++;
        if (x[i] < threshold_lo) cnt_lo++;
    }
    feats[21] = (float)cnt_hi;
    feats[22] = (float)cnt_lo;

    float skew = 0, kurt = 0, energy = 0;
    for (int i = 0; i < 64; i++) {
        float z = xc[i] / sd;
        skew += z * z * z;
        float z2 = z * z;
        kurt += z2 * z2;
        energy += x[i] * x[i];
    }
    feats[23] = skew / 64.0f;
    feats[24] = kurt / 64.0f - 3.0f;
    feats[25] = energy / 64.0f;

    /* 16-bin histogram on [-4,4] */
    float hist[16] = {0};
    for (int i = 0; i < 64; i++) {
        int bin = (int)((x[i] + 4.0f) * 2.0f);  // (x+4)/8*16 = (x+4)*2
        if (bin < 0) bin = 0; else if (bin > 15) bin = 15;
        hist[bin] += 1.0f;
    }
    for (int i = 0; i < 16; i++) hist[i] = hist[i] / 64.0f + 1e-8f;
    float entropy = 0;
    for (int i = 0; i < 16; i++) entropy -= hist[i] * logf(hist[i]);
    feats[26] = entropy;

    float cdf[16], sum = 0;
    for (int i = 0; i < 16; i++) { sum += hist[i]; cdf[i] = sum; }
    for (int i = 0; i < 16; i++) cdf[i] /= sum;

    float centers[16];
    for (int i = 0; i < 16; i++) centers[i] = -4.0f + (i + 0.5f) * 0.5f;

    auto interp = [&](float target) {
        int idx = 0;
        while (idx < 15 && cdf[idx] < target) idx++;
        if (idx == 0) return centers[0];
        if (idx == 15) return centers[15];
        float t = (target - cdf[idx-1]) / (cdf[idx] - cdf[idx-1] + 1e-8f);
        return centers[idx-1] + t * (centers[idx] - centers[idx-1]);
    };

    feats[27] = interp(0.5f);
    feats[28] = interp(0.75f) - interp(0.25f);
    feats[29] = xmax - feats[27];
    feats[30] = feats[27] - xmin;
    feats[31] = feats[9] / (feats[6] + 1e-8f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 32 || nclass != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (nfeat * 2 + nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *feat_mean = (float *)(hd + 3);
    float *feat_std  = feat_mean + nfeat;
    float *W = feat_std + nfeat;
    float *b = W + nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[32], norm_feats[32], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < 32; j++) norm_feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < 32; j++) {
            scores[0] += norm_feats[j] * W[j * 2 + 0];
            scores[1] += norm_feats[j] * W[j * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```