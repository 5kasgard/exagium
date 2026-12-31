```hypothesis
Family: label-anomfeat (linear model on engineered anomaly features)
Why: The task is detecting three specific anomaly types (spike, level shift, frequency change) in 64-sample quantized sinusoids. A linear model on raw bytes cannot easily capture these temporal patterns. Hand-crafted features (mean, variance, diff stats, autocorrelations, zero-crossings, etc.) directly target the anomaly signatures, giving a strong low-dimensional representation. A logistic regression on ~20 features will be far more accurate than label-linear on raw bytes, while inference cost remains tiny (O(F*d) with F<<d).
Failure signal: If dev accuracy does not exceed label-linear by >2pp, the features are insufficient or the linear head is too weak.
```

```python
"""label-anomfeat: linear model on engineered anomaly features for 64-sample windows.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
F_DIM = 20  # number of engineered features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quant_to_float(b):
    """Convert quantized byte back to float: (byte/255)*8 - 4"""
    return (b.astype(np.float64) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> returns (n, F_DIM) float64 features"""
    n = X_bytes.shape[0]
    X = quant_to_float(X_bytes)
    feats = np.zeros((n, F_DIM), dtype=np.float64)

    for i in range(n):
        x = X[i]
        # 1. mean
        feats[i, 0] = x.mean()
        # 2. std
        feats[i, 1] = x.std()
        # 3. range
        feats[i, 2] = x.max() - x.min()
        # 4. mean abs first diff
        d1 = np.diff(x)
        feats[i, 3] = np.abs(d1).mean()
        # 5. max abs first diff
        feats[i, 4] = np.abs(d1).max()
        # 6. mean abs second diff
        d2 = np.diff(d1)
        feats[i, 5] = np.abs(d2).mean()
        # 7-10. autocorrelation at lags 1-4
        xc = x - x.mean()
        var = xc.var() + 1e-12
        for lag in range(1, 5):
            if lag < len(x):
                feats[i, 6 + lag - 1] = (xc[:-lag] * xc[lag:]).mean() / var
            else:
                feats[i, 6 + lag - 1] = 0.0
        # 11. zero crossings of first diff
        feats[i, 10] = np.sum((d1[:-1] * d1[1:]) < 0)
        # 12. zero crossings of signal (after removing mean)
        feats[i, 11] = np.sum((xc[:-1] * xc[1:]) < 0)
        # 13. skewness
        m3 = ((xc) ** 3).mean()
        feats[i, 12] = m3 / (var ** 1.5 + 1e-12)
        # 14. kurtosis (excess)
        m4 = ((xc) ** 4).mean()
        feats[i, 13] = m4 / (var ** 2 + 1e-12) - 3.0
        # 15. high-freq energy (sum of squares of first diff)
        feats[i, 14] = (d1 ** 2).sum()
        # 16. low-freq energy (sum of squares of moving avg window 5)
        if len(x) >= 5:
            ma = np.convolve(x, np.ones(5)/5, mode='valid')
            feats[i, 15] = (ma ** 2).sum()
        else:
            feats[i, 15] = 0.0
        # 17. max abs deviation from median
        med = np.median(x)
        feats[i, 16] = np.max(np.abs(x - med))
        # 18. median absolute deviation (MAD)
        feats[i, 17] = np.median(np.abs(x - med))
        # 19. ratio max abs first diff / std
        feats[i, 18] = feats[i, 4] / (feats[i, 1] + 1e-12)
        # 20. ratio mean abs first diff / std
        feats[i, 19] = feats[i, 3] / (feats[i, 1] + 1e-12)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Extract features
    Z = extract_features(X_bytes).astype(np.float32)
    n, F = Z.shape
    assert F == F_DIM

    # Standardize features on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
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

    # Pack weights: magic, F, C, mu[F], sd[F], W[F*C], b[C] (all float32 little-endian)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Computes 20 engineered features from 64-byte window, standardizes, applies linear model. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define F_DIM 20
#define WINDOW 64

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

/* Convert quantized byte to float: (byte/255)*8 - 4 */
static inline float q2f(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

/* Compute 20 features for one window of 64 floats */
static void compute_features(const float *x, float *feat) {
    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < WINDOW; i++) {
        sum += x[i];
    }
    double mean = sum / WINDOW;
    for (int i = 0; i < WINDOW; i++) {
        double d = x[i] - mean;
        sum2 += d * d;
    }
    double var = sum2 / WINDOW;
    double std = sqrt(var + 1e-12);

    float xmin = x[0], xmax = x[0];
    for (int i = 1; i < WINDOW; i++) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    feat[2] = xmax - xmin; // range

    // first differences
    double d1_sumabs = 0.0, d1_maxabs = 0.0;
    float d1[WINDOW - 1];
    for (int i = 0; i < WINDOW - 1; i++) {
        d1[i] = x[i + 1] - x[i];
        double ad = fabs(d1[i]);
        d1_sumabs += ad;
        if (ad > d1_maxabs) d1_maxabs = ad;
    }
    feat[3] = d1_sumabs / (WINDOW - 1); // mean abs first diff
    feat[4] = d1_maxabs;                // max abs first diff

    // second differences
    double d2_sumabs = 0.0;
    for (int i = 0; i < WINDOW - 2; i++) {
        double d2 = d1[i + 1] - d1[i];
        d2_sumabs += fabs(d2);
    }
    feat[5] = d2_sumabs / (WINDOW - 2); // mean abs second diff

    // autocorrelation lags 1-4
    for (int lag = 1; lag <= 4; lag++) {
        double num = 0.0;
        for (int i = 0; i < WINDOW - lag; i++) {
            num += (x[i] - mean) * (x[i + lag] - mean);
        }
        feat[6 + lag - 1] = num / (WINDOW - lag) / (var + 1e-12);
    }

    // zero crossings of first diff
    int zc_d1 = 0;
    for (int i = 0; i < WINDOW - 2; i++) {
        if (d1[i] * d1[i + 1] < 0) zc_d1++;
    }
    feat[10] = (float)zc_d1;

    // zero crossings of signal (centered)
    int zc_x = 0;
    for (int i = 0; i < WINDOW - 1; i++) {
        if ((x[i] - mean) * (x[i + 1] - mean) < 0) zc_x++;
    }
    feat[11] = (float)zc_x;

    // skewness and kurtosis
    double m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < WINDOW; i++) {
        double d = x[i] - mean;
        double d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m3 /= WINDOW;
    m4 /= WINDOW;
    feat[12] = m3 / (pow(var, 1.5) + 1e-12); // skewness
    feat[13] = m4 / (var * var + 1e-12) - 3.0; // excess kurtosis

    // high-freq energy (sum of squares of first diff)
    double hf = 0.0;
    for (int i = 0; i < WINDOW - 1; i++) hf += d1[i] * d1[i];
    feat[14] = hf;

    // low-freq energy (moving average window 5)
    double lf = 0.0;
    if (WINDOW >= 5) {
        for (int i = 0; i <= WINDOW - 5; i++) {
            double ma = 0.0;
            for (int j = 0; j < 5; j++) ma += x[i + j];
            ma /= 5.0;
            lf += ma * ma;
        }
    }
    feat[15] = lf;

    // median and MAD (approximate via sorting a copy)
    float sorted[WINDOW];
    memcpy(sorted, x, sizeof(sorted));
    for (int i = 0; i < WINDOW - 1; i++) {
        for (int j = i + 1; j < WINDOW; j++) {
            if (sorted[j] < sorted[i]) {
                float tmp = sorted[i]; sorted[i] = sorted[j]; sorted[j] = tmp;
            }
        }
    }
    float med = sorted[WINDOW / 2];
    feat[16] = 0.0;
    for (int i = 0; i < WINDOW; i++) {
        float ad = fabs(x[i] - med);
        if (ad > feat[16]) feat[16] = ad; // max abs dev from median
    }
    // MAD
    float mad_arr[WINDOW];
    for (int i = 0; i < WINDOW; i++) mad_arr[i] = fabs(x[i] - med);
    for (int i = 0; i < WINDOW - 1; i++) {
        for (int j = i + 1; j < WINDOW; j++) {
            if (mad_arr[j] < mad_arr[i]) {
                float tmp = mad_arr[i]; mad_arr[i] = mad_arr[j]; mad_arr[j] = tmp;
            }
        }
    }
    feat[17] = mad_arr[WINDOW / 2];

    // ratios
    feat[18] = feat[4] / (std + 1e-12f); // max abs first diff / std
    feat[19] = feat[3] / (std + 1e-12f); // mean abs first diff / std

    feat[0] = mean;
    feat[1] = std;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != F_DIM || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F_DIM];
    float xf[WINDOW];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != WINDOW) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WINDOW); return 3; }
        for (int j = 0; j < WINDOW; j++) xf[j] = q2f(xi[j]);
        compute_features(xf, feat);
        // standardize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - mu[f]) / sd[f];
        // linear model
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < F; f++) {
            scores[0] += feat[f] * W[f * C + 0];
            scores[1] += feat[f] * W[f * C + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```