```hypothesis
Family "anomlp": 19 hand-crafted statistical/differential features (mean, std, skew, kurtosis, max, min, range, MAD, peaks, 1st/2nd diff stats, autocorr lags 1-2, zero-crossing rate, tail fractions, high-frequency energy) fed to a 1-hidden-layer MLP (16 ReLU units). Captures spike, level-shift, and frequency-change anomalies better than per-byte linear models. Expects >0.982 dev accuracy at ~5k instructions; if accuracy ≤0.982 the feature set is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM" in little-endian
FEATURE_DIM = 19

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # arr: uint8[64] -> float64[64] with (x+4)/8*255 mapping inverted
    return (arr.astype(np.float64) / 255.0) * 8.0 - 4.0

def compute_features(x):
    # x: float64[64]
    mean = x.mean()
    std = x.std()
    if std == 0:
        std = 1.0
    skew = ((x - mean)**3).mean() / (std**3 + 1e-8)
    kurt = ((x - mean)**4).mean() / (std**4 + 1e-8) - 3.0
    max_val = x.max()
    min_val = x.min()
    range_val = max_val - min_val
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
    diff1 = np.diff(x)
    max_diff1 = np.abs(diff1).max()
    mean_abs_diff1 = np.abs(diff1).mean()
    diff2 = np.diff(diff1)
    max_diff2 = np.abs(diff2).max()
    mean_abs_diff2 = np.abs(diff2).mean()
    if std > 0:
        acf1 = np.corrcoef(x[:-1], x[1:])[0,1]
        acf2 = np.corrcoef(x[:-2], x[2:])[0,1]
    else:
        acf1 = 0.0
        acf2 = 0.0
    zero_cross = ((x[:-1] * x[1:]) < 0).sum() / 63.0
    frac_high = (x > mean + 3*std).mean()
    frac_low = (x < mean - 3*std).mean()
    energy_high = (diff1**2).sum()
    return np.array([mean, std, skew, kurt, max_val, min_val, range_val, mad, peaks,
                     max_diff1, mean_abs_diff1, max_diff2, mean_abs_diff2,
                     acf1, acf2, zero_cross, frac_high, frac_low, energy_high], dtype=np.float64)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Compute features
    X_feat = np.zeros((n, FEATURE_DIM), dtype=np.float64)
    for i in range(n):
        X_feat[i] = compute_features(bytes_to_float(X_bytes[i]))

    # Normalize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = ((X_feat - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Init MLP
    W1 = (rng.uniform(-1, 1, (FEATURE_DIM, HIDDEN)) * math.sqrt(6.0 / FEATURE_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X_norm[idx], y[idx]
            # Forward
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            # Backward
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, FEATURE_DIM, HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int feat_dim = hd[1], hidden = hd[2], C = hd[3];
    if (feat_dim != 19 || hidden != 16 || C != 2) { fprintf(stderr, "bad architecture dims\n"); return 3; }
    long expected = 16 + 4L * (feat_dim * 2 + feat_dim * hidden + hidden + hidden * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *feat_mean = ptr; ptr += feat_dim;
    const float *feat_std  = ptr; ptr += feat_dim;
    const float *W1 = ptr; ptr += feat_dim * hidden;
    const float *b1 = ptr; ptr += hidden;
    const float *W2 = ptr; ptr += hidden * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * feat_dim);
    float *hidden_buf = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float
        double xf[64];
        for (int j = 0; j < 64; j++) {
            xf[j] = (xi[j] / 255.0) * 8.0 - 4.0;
        }

        // Compute features (matching Python exactly)
        double mean = 0.0;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0;

        double std = 0.0;
        for (int j = 0; j < 64; j++) {
            double d = xf[j] - mean;
            std += d * d;
        }
        std = sqrt(std / 64.0);
        if (std == 0.0) std = 1.0;

        double skew = 0.0, kurt = 0.0;
        for (int j = 0; j < 64; j++) {
            double d = (xf[j] - mean) / std;
            skew += d * d * d;
            kurt += d * d * d * d;
        }
        skew /= 64.0;
        kurt = kurt / 64.0 - 3.0;

        double max_val = xf[0], min_val = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > max_val) max_val = xf[j];
            if (xf[j] < min_val) min_val = xf[j];
        }
        double range_val = max_val - min_val;

        // Median and MAD
        double sorted[64];
        memcpy(sorted, xf, sizeof(xf));
        for (int a = 0; a < 63; a++)
            for (int b = a+1; b < 64; b++)
                if (sorted[a] > sorted[b]) { double t=sorted[a]; sorted[a]=sorted[b]; sorted[b]=t; }
        double median = (sorted[31] + sorted[32]) * 0.5;
        double abs_dev[64];
        for (int j = 0; j < 64; j++) abs_dev[j] = fabs(xf[j] - median);
        for (int a = 0; a < 63; a++)
            for (int b = a+1; b < 64; b++)
                if (abs_dev[a] > abs_dev[b]) { double t=abs_dev[a]; abs_dev[a]=abs_dev[b]; abs_dev[b]=t; }
        double mad = (abs_dev[31] + abs_dev[32]) * 0.5;

        // Peaks
        int peaks = 0;
        for (int j = 1; j < 63; j++)
            if (xf[j] > xf[j-1] && xf[j] > xf[j+1]) peaks++;

        // First differences
        double diff1[63];
        double max_diff1 = 0.0, mean_abs_diff1 = 0.0;
        for (int j = 0; j < 63; j++) {
            diff1[j] = xf[j+1] - xf[j];
            double ad = fabs(diff1[j]);
            if (ad > max_diff1) max_diff1 = ad;
            mean_abs_diff1 += ad;
        }
        mean_abs_diff1 /= 63.0;

        // Second differences
        double diff2[62];
        double max_diff2 = 0.0, mean_abs_diff2 = 0.0;
        for (int j = 0; j < 62; j++) {
            diff2[j] = diff1[j+1] - diff1[j];
            double ad = fabs(diff2[j]);
            if (ad > max_diff2) max_diff2 = ad;
            mean_abs_diff2 += ad;
        }
        mean_abs_diff2 /= 62.0;

        // Autocorrelation lag 1 and 2
        double acf1 = 0.0, acf2 = 0.0;
        if (std > 0.0) {
            double num1 = 0.0, num2 = 0.0;
            for (int j = 0; j < 63; j++) num1 += (xf[j] - mean) * (xf[j+1] - mean);
            acf1 = num1 / (63.0 * std * std);
            for (int j = 0; j < 62; j++) num2 += (xf[j] - mean) * (xf[j+2] - mean);
            acf2 = num2 / (62.0 * std * std);
        }

        // Zero-crossing rate
        int zero_cross = 0;
        for (int j = 0; j < 63; j++)
            if (xf[j] * xf[j+1] < 0.0) zero_cross++;
        double zcr = zero_cross / 63.0;

        // Tail fractions
        int cnt_high = 0, cnt_low = 0;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > mean + 3.0*std) cnt_high++;
            if (xf[j] < mean - 3.0*std) cnt_low++;
        }
        double frac_high = cnt_high / 64.0;
        double frac_low = cnt_low / 64.0;

        // High-frequency energy
        double energy_high = 0.0;
        for (int j = 0; j < 63; j++) energy_high += diff1[j] * diff1[j];

        // Pack features
        double raw_feat[19] = {mean, std, skew, kurt, max_val, min_val, range_val, mad, (double)peaks,
                               max_diff1, mean_abs_diff1, max_diff2, mean_abs_diff2,
                               acf1, acf2, zcr, frac_high, frac_low, energy_high};
        for (int f = 0; f < feat_dim; f++)
            features[f] = (float)((raw_feat[f] - feat_mean[f]) / feat_std[f]);

        // MLP forward
        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int f = 0; f < feat_dim; f++)
                sum += features[f] * W1[f * hidden + h];
            hidden_buf[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++)
                sum += hidden_buf[h] * W2[h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```