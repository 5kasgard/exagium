```hypothesis
Family: statmlp (statistical features + tiny MLP). The 64-byte windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Handcrafted statistical features (moments, differences, autocorrelation, peaks, quantiles) capture these distortions well. A 1-hidden-layer MLP (16 units) on 25 features is extremely fast at inference and should surpass the linear baseline (0.9695) while staying far cheaper than CNN-based models. If dev accuracy is below 0.975 or instruction count exceeds 10k, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# MLP architecture
N_FEATURES = 25
HIDDEN = 16
CLASSES = 2

# Training hyperparameters
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # max samples seen

MAGIC = 0x53544D4C  # 'STML'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, N_FEATURES) float32"""
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)
    for i in range(n):
        x = X_bytes[i].astype(np.float32)  # 0..255
        # basic stats
        mean = x.mean()
        std = x.std()
        feats[i, 0] = mean
        feats[i, 1] = std
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        # quantiles via sorting
        xs = np.sort(x)
        feats[i, 4] = xs[31]          # median (index 31 of 64)
        feats[i, 5] = xs[15]          # 25th percentile
        feats[i, 6] = xs[47]          # 75th percentile
        # first differences
        diff = x[1:] - x[:-1]         # length 63
        feats[i, 7] = diff.mean()
        feats[i, 8] = diff.std()
        feats[i, 9] = diff.max()
        feats[i, 10] = diff.min()
        feats[i, 11] = np.abs(diff).mean()
        # second differences
        diff2 = x[2:] - 2*x[1:-1] + x[:-2]  # length 62
        feats[i, 12] = diff2.mean()
        feats[i, 13] = diff2.std()
        # zero-crossing rate of centered signal
        centered = x - mean
        zc = ((centered[:-1] * centered[1:]) < 0).sum()
        feats[i, 14] = zc / 63.0
        # peak count
        peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
        feats[i, 15] = peaks
        # autocorrelation at lags 1,2,3
        var = std * std
        if var > 0:
            for lag, idx in [(1, 16), (2, 17), (3, 18)]:
                corr = (centered[:-lag] * centered[lag:]).sum() / ((64 - lag) * var)
                feats[i, idx] = corr
        else:
            feats[i, 16:19] = 0.0
        # energy
        feats[i, 19] = (x * x).sum()
        # mean absolute deviation from median
        feats[i, 20] = np.abs(x - feats[i, 4]).mean()
        # range
        feats[i, 21] = feats[i, 3] - feats[i, 2]
        # interquartile range
        feats[i, 22] = feats[i, 6] - feats[i, 5]
        # skewness (using centered)
        feats[i, 23] = ((centered ** 3).mean()) / (std ** 3 + 1e-8)
        # kurtosis excess
        feats[i, 24] = ((centered ** 4).mean()) / (var * var + 1e-8) - 3.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # feature extraction
    X = extract_features(X_bytes)  # (n, N_FEATURES)

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / N_FEATURES), (N_FEATURES, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, CLASSES))).astype(np.float32)
    b2 = np.zeros(CLASSES, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # gradient
            g = softmax_grad(logits, yb)
            # backprop
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            grad_h = g @ W2.T
            grad_h[h <= 0] = 0  # ReLU mask
            grad_W1 = xb.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, n_features, hidden, classes, then W1, b1, W2, b2 (row-major float32)
    out = struct.pack("<4i", MAGIC, N_FEATURES, HIDDEN, CLASSES)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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

/* insertion sort for 64 floats */
static void sort_f32(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    /* basic stats */
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    if (var < 0) var = 0;
    float std = sqrtf(var);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;

    /* quantiles via sorting */
    float xs[64];
    memcpy(xs, xf, 64 * sizeof(float));
    sort_f32(xs, 64);
    feat[4] = xs[31];   /* median */
    feat[5] = xs[15];   /* 25th */
    feat[6] = xs[47];   /* 75th */

    /* first differences */
    float diff_sum = 0.0f, diff_sum2 = 0.0f, diff_abs_sum = 0.0f;
    float diff_min = 255.0f, diff_max = -255.0f;
    for (int i = 0; i < 63; i++) {
        float d = xf[i+1] - xf[i];
        diff_sum += d;
        diff_sum2 += d * d;
        diff_abs_sum += fabsf(d);
        if (d < diff_min) diff_min = d;
        if (d > diff_max) diff_max = d;
    }
    feat[7] = diff_sum / 63.0f;
    float diff_var = diff_sum2 / 63.0f - feat[7] * feat[7];
    feat[8] = sqrtf(diff_var > 0 ? diff_var : 0);
    feat[9] = diff_max;
    feat[10] = diff_min;
    feat[11] = diff_abs_sum / 63.0f;

    /* second differences */
    float diff2_sum = 0.0f, diff2_sum2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = xf[i+2] - 2.0f * xf[i+1] + xf[i];
        diff2_sum += d2;
        diff2_sum2 += d2 * d2;
    }
    feat[12] = diff2_sum / 62.0f;
    float diff2_var = diff2_sum2 / 62.0f - feat[12] * feat[12];
    feat[13] = sqrtf(diff2_var > 0 ? diff2_var : 0);

    /* zero-crossing rate of centered signal */
    int zc = 0;
    float prev = xf[0] - mean;
    for (int i = 1; i < 64; i++) {
        float cur = xf[i] - mean;
        if (prev * cur < 0) zc++;
        prev = cur;
    }
    feat[14] = zc / 63.0f;

    /* peak count */
    int peaks = 0;
    for (int i = 1; i < 63; i++) {
        if (xf[i] > xf[i-1] && xf[i] > xf[i+1]) peaks++;
    }
    feat[15] = (float)peaks;

    /* autocorrelation at lags 1,2,3 */
    if (var > 0) {
        for (int lag = 1; lag <= 3; lag++) {
            float corr = 0.0f;
            for (int i = 0; i < 64 - lag; i++) {
                corr += (xf[i] - mean) * (xf[i+lag] - mean);
            }
            feat[15 + lag] = corr / ((64 - lag) * var);
        }
    } else {
        feat[16] = feat[17] = feat[18] = 0.0f;
    }

    /* energy */
    feat[19] = sum2;

    /* mean absolute deviation from median */
    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf(xf[i] - feat[4]);
    feat[20] = mad / 64.0f;

    /* range */
    feat[21] = maxv - minv;

    /* interquartile range */
    feat[22] = feat[6] - feat[5];

    /* skewness */
    float skew_sum = 0.0f;
    for (int i = 0; i < 64; i++) {
        float c = xf[i] - mean;
        skew_sum += c * c * c;
    }
    feat[23] = (std > 0) ? (skew_sum / 64.0f) / (std * std * std) : 0.0f;

    /* kurtosis excess */
    float kurt_sum = 0.0f;
    for (int i = 0; i < 64; i++) {
        float c = xf[i] - mean;
        kurt_sum += c * c * c * c;
    }
    feat[24] = (var > 0) ? (kurt_sum / 64.0f) / (var * var) - 3.0f : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hd[1], hidden = hd[2], classes = hd[3];
    if (n_features != 25 || hidden != 16 || classes != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected = 16 +
        (size_t)n_features * hidden * 4 +
        (size_t)hidden * 4 +
        (size_t)hidden * classes * 4 +
        (size_t)classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (size_t)n_features * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (size_t)hidden * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[25];
    float hidden_buf[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);

        /* hidden layer */
        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int f = 0; f < n_features; f++) sum += feat[f] * W1[f * hidden + h];
            hidden_buf[h] = sum > 0 ? sum : 0;  // ReLU
        }

        /* output layer */
        for (int c = 0; c < classes; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++) sum += hidden_buf[h] * W2[h * classes + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```