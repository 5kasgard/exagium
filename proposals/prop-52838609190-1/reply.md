```hypothesis
Family: label-stat — logistic regression on 16 handcrafted window statistics (moments, differences, autocorrelations).
Why: Anomalies (spike, level shift, frequency change) are global or local distortions that manifest strongly in aggregate statistics (mean, variance, derivative extremes, autocorrelation) rather than in fixed byte positions. The per-byte linear model wastes capacity learning position-specific baselines; a statistic-based model pools evidence across the 64-sample window and is invariant to anomaly location.
Failure signal: If dev accuracy does not exceed label-linear by >1%, the anomalies may be phase-locked or require fine-grained spectral details not captured by these 16 statistics.
```

```python
"""label-stat: logistic regression on 16 window-level statistics for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Weights format: magic(0x53544154), nfeat, nclass, mean[nfeat], std[nfeat], W[nfeat*nclass], b[nclass] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
NFEAT = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(b):
    """Convert 64 uint8 bytes to float32 signal approx (x+4)/8*255 -> x = (b/255)*8 - 4."""
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(x):
    """x: (64,) float32 signal. Return (16,) float32 features."""
    # Basic moments
    mean = x.mean()
    std = x.std()
    mn = x.min()
    mx = x.max()
    rng = mx - mn

    # First differences
    d1 = np.diff(x)
    mean_d1 = d1.mean()
    std_d1 = d1.std()
    max_d1 = d1.max()
    min_d1 = d1.min()

    # Second differences
    d2 = np.diff(d1)
    mean_d2 = d2.mean()
    std_d2 = d2.std()

    # Autocorrelation at lag 1 and 2
    if std > 1e-8:
        xc = x - mean
        acf1 = (xc[:-1] * xc[1:]).mean() / (std * std)
        acf2 = (xc[:-2] * xc[2:]).mean() / (std * std)
    else:
        acf1 = acf2 = 0.0

    # Skewness and kurtosis (excess)
    if std > 1e-8:
        z = (x - mean) / std
        skew = (z ** 3).mean()
        kurt = (z ** 4).mean() - 3.0
    else:
        skew = kurt = 0.0

    # Robust range (90th - 10th percentile)
    p10 = np.percentile(x, 10)
    p90 = np.percentile(x, 90)
    robust_range = p90 - p10

    feats = np.array([mean, std, mn, mx, rng,
                      mean_d1, std_d1, max_d1, min_d1,
                      mean_d2, std_d2,
                      acf1, acf2,
                      skew, kurt,
                      robust_range], dtype=np.float32)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    # Load training data
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    n = len(train_recs)
    assert n == len(key_recs)
    d = card["input"]["bytes"]
    assert d == 64

    X = np.zeros((n, NFEAT), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i, (rec, key) in enumerate(zip(train_recs, key_recs)):
        assert len(rec) == d
        assert len(key) == 1
        x = dequantize(np.frombuffer(rec, dtype=np.uint8))
        X[i] = compute_features(x)
        y[i] = key[0]

    C = card["classes"]
    assert C == 2

    # Normalize features
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (X - feat_mean) / feat_std

    # Logistic regression (linear)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, C)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes 16 window statistics, normalizes, applies logistic regression, outputs argmax class byte. */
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

/* Compute 16 features from 64 uint8 bytes (dequantized to float). */
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }

    // Mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    // Std, min, max
    float std = 0.0f, mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        std += d * d;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    std = sqrtf(std / 64.0f);
    float rng = mx - mn;

    // First differences
    float d1[63];
    float mean_d1 = 0.0f, max_d1 = -1e9f, min_d1 = 1e9f;
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i+1] - x[i];
        mean_d1 += d1[i];
        if (d1[i] > max_d1) max_d1 = d1[i];
        if (d1[i] < min_d1) min_d1 = d1[i];
    }
    mean_d1 /= 63.0f;
    float std_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - mean_d1;
        std_d1 += d * d;
    }
    std_d1 = sqrtf(std_d1 / 63.0f);

    // Second differences
    float d2[62];
    float mean_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        mean_d2 += d2[i];
    }
    mean_d2 /= 62.0f;
    float std_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = d2[i] - mean_d2;
        std_d2 += d * d;
    }
    std_d2 = sqrtf(std_d2 / 62.0f);

    // Autocorrelation lag 1, 2
    float acf1 = 0.0f, acf2 = 0.0f;
    if (std > 1e-8f) {
        for (int i = 0; i < 63; i++) acf1 += (x[i] - mean) * (x[i+1] - mean);
        acf1 /= (63.0f * std * std);
        for (int i = 0; i < 62; i++) acf2 += (x[i] - mean) * (x[i+2] - mean);
        acf2 /= (62.0f * std * std);
    }

    // Skewness, kurtosis
    float skew = 0.0f, kurt = 0.0f;
    if (std > 1e-8f) {
        for (int i = 0; i < 64; i++) {
            float z = (x[i] - mean) / std;
            skew += z * z * z;
            kurt += z * z * z * z;
        }
        skew /= 64.0f;
        kurt = kurt / 64.0f - 3.0f;
    }

    // Robust range (10th and 90th percentile) - approximate via sorting
    float sorted[64];
    memcpy(sorted, x, sizeof(sorted));
    // Simple insertion sort (64 is tiny)
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j+1] = sorted[j];
            j--;
        }
        sorted[j+1] = key;
    }
    float p10 = sorted[6];  // 0.1*64 = 6.4 -> index 6
    float p90 = sorted[57]; // 0.9*64 = 57.6 -> index 57
    float robust_range = p90 - p10;

    // Pack features in same order as Python
    feat[0] = mean;
    feat[1] = std;
    feat[2] = mn;
    feat[3] = mx;
    feat[4] = rng;
    feat[5] = mean_d1;
    feat[6] = std_d1;
    feat[7] = max_d1;
    feat[8] = min_d1;
    feat[9] = mean_d2;
    feat[10] = std_d2;
    feat[11] = acf1;
    feat[12] = acf2;
    feat[13] = skew;
    feat[14] = kurt;
    feat[15] = robust_range;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 16 || nclass != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (nfeat * 2 + nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(hd + 3);
    float *feat_std = feat_mean + nfeat;
    float *W = feat_std + nfeat;
    float *b = W + nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // Normalize and compute logits
        for (int c = 0; c < nclass; c++) logits[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < nclass; c++) logits[c] += z * W[f * nclass + c];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```