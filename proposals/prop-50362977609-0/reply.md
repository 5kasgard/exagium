```hypothesis
Family: label-featlin (feature-based linear model). Anomalies (spike, level shift, frequency change) create distinct statistical signatures in the 64-sample window. Handcrafted features (mean, std, max, min, differences, autocorrelations, skewness, kurtosis, energy, zero-crossings, high-count) capture these temporal patterns more efficiently than per-byte linear weights, reducing dimensionality from 64 to 16 while preserving discriminative information. This should improve accuracy over label-linear (which ignores temporal structure) and lower inference cost (fewer multiply-adds). If dev accuracy does not exceed label-linear by at least 0.5% absolute, the features are insufficient and a more expressive model is needed.
```

```python
"""Feature-based linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes 16 handcrafted features per 64-byte window, normalizes them, trains logistic regression with Adam.
Exports: magic 0x46454C31, num_features, C, feature_means[num_features], feature_stds[num_features],
         W[num_features*C] (row-major), b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FEATURES = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    for i in range(n):
        x = Xf[i]
        mu = x.mean()
        sd = x.std()
        feats[i,0] = mu
        feats[i,1] = sd
        feats[i,2] = x.max()
        feats[i,3] = x.min()
        diff1 = np.abs(np.diff(x))
        feats[i,4] = diff1.max() if len(diff1) else 0.0
        feats[i,5] = diff1.mean() if len(diff1) else 0.0
        diff2 = np.abs(x[2:] - 2*x[1:-1] + x[:-2])
        feats[i,6] = diff2.max() if len(diff2) else 0.0
        feats[i,7] = diff2.mean() if len(diff2) else 0.0
        if sd > 1e-6:
            ac1 = np.corrcoef(x[:-1], x[1:])[0,1]
            feats[i,8] = ac1 if not np.isnan(ac1) else 0.0
            ac2 = np.corrcoef(x[:-2], x[2:])[0,1]
            feats[i,9] = ac2 if not np.isnan(ac2) else 0.0
        else:
            feats[i,8] = 0.0
            feats[i,9] = 0.0
        if sd > 1e-6:
            z = (x - mu) / sd
            feats[i,10] = (z**3).mean()
            feats[i,11] = (z**4).mean() - 3.0
        else:
            feats[i,10] = 0.0
            feats[i,11] = 0.0
        feats[i,12] = feats[i,2] - feats[i,3]  # peak-to-peak
        feats[i,13] = (x**2).sum()             # energy
        zc = ((x[:-1] - mu) * (x[1:] - mu) < 0).sum()
        feats[i,14] = float(zc)                # zero crossings
        if sd > 1e-6:
            feats[i,15] = float(np.sum(x > mu + 2*sd))  # high count
        else:
            feats[i,15] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = compute_features(X).astype(np.float32)
    # Normalize features
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    n, k = Z.shape
    assert k == NUM_FEATURES
    # Initialize weights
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
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin
    # magic, num_features, C
    out = struct.pack("<3i", 0x46454C31, NUM_FEATURES, C)
    # feature means and stds
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    # W (row-major: k*C) and b
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feature-based linear model for anomaly detection: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class index). */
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

#define NUM_FEATURES 16

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float mu = 0.0f;
    for (int i = 0; i < 64; i++) mu += xf[i];
    mu /= 64.0f;

    float sd2 = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mu; sd2 += d*d; }
    float sd = sqrtf(sd2 / 64.0f);

    float xmax = xf[0], xmin = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] > xmax) xmax = xf[i];
        if (xf[i] < xmin) xmin = xf[i];
    }

    float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(xf[i] - xf[i-1]);
        if (d > max_abs_diff1) max_abs_diff1 = d;
        sum_abs_diff1 += d;
    }
    float mean_abs_diff1 = sum_abs_diff1 / 63.0f;

    float max_abs_diff2 = 0.0f, sum_abs_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d = fabsf(xf[i] - 2.0f*xf[i-1] + xf[i-2]);
        if (d > max_abs_diff2) max_abs_diff2 = d;
        sum_abs_diff2 += d;
    }
    float mean_abs_diff2 = sum_abs_diff2 / 62.0f;

    float ac1 = 0.0f, ac2 = 0.0f;
    if (sd > 1e-6f) {
        float cov1 = 0.0f, cov2 = 0.0f;
        for (int i = 0; i < 63; i++) cov1 += (xf[i] - mu) * (xf[i+1] - mu);
        ac1 = cov1 / (63.0f * sd * sd);
        for (int i = 0; i < 62; i++) cov2 += (xf[i] - mu) * (xf[i+2] - mu);
        ac2 = cov2 / (62.0f * sd * sd);
        if (isnan(ac1)) ac1 = 0.0f;
        if (isnan(ac2)) ac2 = 0.0f;
    }

    float skew = 0.0f, kurt = 0.0f;
    if (sd > 1e-6f) {
        float m3 = 0.0f, m4 = 0.0f;
        for (int i = 0; i < 64; i++) {
            float z = (xf[i] - mu) / sd;
            m3 += z*z*z;
            m4 += z*z*z*z;
        }
        skew = m3 / 64.0f;
        kurt = m4 / 64.0f - 3.0f;
    }

    float peak_to_peak = xmax - xmin;

    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += xf[i] * xf[i];

    int zc = 0;
    for (int i = 0; i < 63; i++) {
        if ((xf[i] - mu) * (xf[i+1] - mu) < 0.0f) zc++;
    }
    float zero_crossings = (float)zc;

    int high_cnt = 0;
    if (sd > 1e-6f) {
        float thresh = mu + 2.0f * sd;
        for (int i = 0; i < 64; i++) if (xf[i] > thresh) high_cnt++;
    }
    float high_count = (float)high_cnt;

    feat[0] = mu;
    feat[1] = sd;
    feat[2] = xmax;
    feat[3] = xmin;
    feat[4] = max_abs_diff1;
    feat[5] = mean_abs_diff1;
    feat[6] = max_abs_diff2;
    feat[7] = mean_abs_diff2;
    feat[8] = ac1;
    feat[9] = ac2;
    feat[10] = skew;
    feat[11] = kurt;
    feat[12] = peak_to_peak;
    feat[13] = energy;
    feat[14] = zero_crossings;
    feat[15] = high_count;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_features = hd[1], C = hd[2];
    if (num_features != NUM_FEATURES || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * (num_features * 2 + (long)num_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + num_features;
    const float *W      = f_std + num_features;
    const float *b      = W + (long)num_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[NUM_FEATURES];
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // Normalize
        for (int f = 0; f < num_features; f++) {
            if (f_std[f] > 1e-6f) feat[f] = (feat[f] - f_mean[f]) / f_std[f];
            else feat[f] = 0.0f;
        }
        // Linear scores
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < num_features; f++) {
            score[0] += feat[f] * W[f * C + 0];
            score[1] += feat[f] * W[f * C + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```