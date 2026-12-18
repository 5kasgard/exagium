```hypothesis
Family: label-stat (statistical features + linear model). The anomaly task involves structured time-series patterns (sinusoids) where anomalies manifest as changes in distribution, frequency, or level. Handcrafted statistical features (moments, autocorrelation, peak counts, differences) capture these succinctly. A linear model on 16 normalized features is extremely fast (microseconds per item) and should outperform per-byte linear models by focusing on relevant temporal statistics. Failure would show if dev accuracy is below label-linear or if feature computation cost exceeds budget.
```
```python
"""label-stat: statistical features + linear model for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x53544154, F, C; float32 feature_means[F], feature_stds[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
F = 16  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    feat[:, 0] = x.mean(axis=1)
    # 1: std
    feat[:, 1] = x.std(axis=1)
    # 2: min
    feat[:, 2] = x.min(axis=1)
    # 3: max
    feat[:, 3] = x.max(axis=1)
    # 4: range
    feat[:, 4] = feat[:, 3] - feat[:, 2]
    # 5: peak count (local maxima)
    diff = np.diff(x, axis=1)  # (n, 63)
    peak = (diff[:, :-1] > 0) & (diff[:, 1:] < 0)
    feat[:, 5] = peak.sum(axis=1)
    # 6: zero crossings (after subtracting mean)
    xc = x - feat[:, 0:1]
    zc = (xc[:, :-1] * xc[:, 1:] < 0).sum(axis=1)
    feat[:, 6] = zc
    # 7: autocorrelation lag 1
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1)
    feat[:, 7] = np.where(den > 0, num / den, 0.0)
    # 8: energy (sum of squares)
    feat[:, 8] = (x * x).sum(axis=1)
    # 9: skewness
    m3 = ((xc) ** 3).sum(axis=1)
    std3 = feat[:, 1] ** 3
    feat[:, 9] = np.where(std3 > 0, m3 / (n * std3), 0.0)  # n=64, but we use 64? Actually m3 sum over 64, divide by 64*std^3
    feat[:, 9] = np.where(feat[:, 1] > 0, m3 / (64 * std3), 0.0)
    # 10: kurtosis (excess)
    m4 = ((xc) ** 4).sum(axis=1)
    std4 = feat[:, 1] ** 4
    feat[:, 10] = np.where(std4 > 0, m4 / (64 * std4) - 3.0, 0.0)
    # 11: first-last difference
    feat[:, 11] = x[:, -1] - x[:, 0]
    # 12: max absolute consecutive difference
    feat[:, 12] = np.abs(diff).max(axis=1)
    # 13: std of first differences
    feat[:, 13] = diff.std(axis=1)
    # 14: mean absolute consecutive difference
    feat[:, 14] = np.abs(diff).mean(axis=1)
    # 15: fraction of samples above mean + 2*std
    thresh = feat[:, 0] + 2 * feat[:, 1]
    feat[:, 15] = (x > thresh[:, None]).sum(axis=1) / 64.0
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    Z = compute_features(X)  # (n, F) float64
    # Normalize features
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std
    Z = Z.astype(np.float32)

    n, k = Z.shape
    assert k == F
    # Linear model: W (F, C), b (C)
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
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    out = struct.pack("<3I", MAGIC, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes 16 statistical features per 64-byte window, normalizes, linear classification. */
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

/* Compute 16 features from 64 bytes (uint8_t). Returns 0 on success. */
static void compute_features(const unsigned char *x, double *feat) {
    double sum = 0.0, sum2 = 0.0;
    double minv = 255.0, maxv = 0.0;
    for (int i = 0; i < 64; i++) {
        double v = x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    double mean = sum / 64.0;
    double variance = sum2 / 64.0 - mean * mean;
    double std = variance > 0 ? sqrt(variance) : 0.0;

    feat[0] = mean;                 // 0 mean
    feat[1] = std;                  // 1 std
    feat[2] = minv;                 // 2 min
    feat[3] = maxv;                 // 3 max
    feat[4] = maxv - minv;          // 4 range

    // 5 peak count
    int peaks = 0;
    for (int i = 1; i < 63; i++) {
        if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;
    }
    feat[5] = peaks;

    // 6 zero crossings (after subtracting mean)
    int zc = 0;
    double prev = x[0] - mean;
    for (int i = 1; i < 64; i++) {
        double cur = x[i] - mean;
        if (prev * cur < 0) zc++;
        prev = cur;
    }
    feat[6] = zc;

    // 7 autocorrelation lag 1
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 63; i++) {
        double a = x[i] - mean;
        double b = x[i+1] - mean;
        num += a * b;
        den += a * a;
    }
    den += (x[63] - mean) * (x[63] - mean);
    feat[7] = (den > 0) ? num / den : 0.0;

    // 8 energy
    feat[8] = sum2;

    // 9 skewness
    double m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = x[i] - mean;
        double d2 = d * d;
        m3 += d * d2;
        m4 += d2 * d2;
    }
    double std3 = std * std * std;
    double std4 = std3 * std;
    feat[9] = (std3 > 0) ? m3 / (64.0 * std3) : 0.0;
    // 10 kurtosis (excess)
    feat[10] = (std4 > 0) ? m4 / (64.0 * std4) - 3.0 : 0.0;

    // 11 first-last difference
    feat[11] = x[63] - x[0];

    // 12 max absolute consecutive difference
    double max_abs_diff = 0.0;
    double sum_abs_diff = 0.0;
    double diff_sq_sum = 0.0;
    for (int i = 0; i < 63; i++) {
        double diff = x[i+1] - x[i];
        double adiff = fabs(diff);
        if (adiff > max_abs_diff) max_abs_diff = adiff;
        sum_abs_diff += adiff;
        diff_sq_sum += diff * diff;
    }
    feat[12] = max_abs_diff;
    // 13 std of first differences
    double mean_diff = sum_abs_diff / 63.0; // actually mean of absolute diff, but we need std of diff (signed)
    // compute mean of signed diff
    double mean_signed_diff = 0.0;
    for (int i = 0; i < 63; i++) mean_signed_diff += x[i+1] - x[i];
    mean_signed_diff /= 63.0;
    double var_diff = 0.0;
    for (int i = 0; i < 63; i++) {
        double d = (x[i+1] - x[i]) - mean_signed_diff;
        var_diff += d * d;
    }
    var_diff /= 63.0;
    feat[13] = sqrt(var_diff);
    // 14 mean absolute consecutive difference
    feat[14] = sum_abs_diff / 63.0;
    // 15 fraction above mean + 2*std
    double thresh = mean + 2.0 * std;
    int count_above = 0;
    for (int i = 0; i < 64; i++) if (x[i] > thresh) count_above++;
    feat[15] = count_above / 64.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad F or C\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *f_mean = (float *)(wb + 12);
    float *f_std = f_mean + F;
    float *W = f_std + F;
    float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize and compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float val = (float)((feat[f] - f_mean[f]) / f_std[f]);
            for (int c = 0; c < C; c++) scores[c] += val * W[f * C + c];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```