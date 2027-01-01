```hypothesis
Propose a feature-based logistic regression family (label-featlog) using 20 hand-crafted time-series features: mean, std, min, max, range, mean/max absolute first difference, mean absolute second difference, peak count, autocorrelations at lags 1-8, and half-window mean/std/acf1 differences. These features directly target the three anomaly types (spike, level shift, frequency change) while keeping inference extremely cheap (20 floats, one dot product). If dev accuracy does not exceed label-linear's 0.9695 or reach the current front (0.988), the feature set is insufficient.
```

```python
"""Feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x414E4F4D, n_features, feature_means, feature_stds, W, b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
N_FEATURES = 20
CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, 20) float32
    x = X.astype(np.float32)
    n = x.shape[0]
    feat = np.zeros((n, N_FEATURES), dtype=np.float32)

    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-8
    min_ = x.min(axis=1)
    max_ = x.max(axis=1)
    range_ = max_ - min_

    diff1 = np.abs(np.diff(x, axis=1))
    mean_abs_diff1 = diff1.mean(axis=1)
    max_abs_diff1 = diff1.max(axis=1)

    diff2 = np.abs(np.diff(x, n=2, axis=1))
    mean_abs_diff2 = diff2.mean(axis=1)

    peaks = ((x[:, 1:-1] > x[:, :-2]) & (x[:, 1:-1] > x[:, 2:])).sum(axis=1)

    xc = x - mean[:, None]
    var = std * std
    acf = np.zeros((n, 8), dtype=np.float32)
    for lag in range(1, 9):
        cov = (xc[:, :-lag] * xc[:, lag:]).mean(axis=1)
        acf[:, lag - 1] = cov / var

    half = 32
    mean_first = x[:, :half].mean(axis=1)
    mean_second = x[:, half:].mean(axis=1)
    mean_diff_half = mean_first - mean_second

    std_first = x[:, :half].std(axis=1)
    std_second = x[:, half:].std(axis=1)
    std_diff_half = std_first - std_second

    xc_first = x[:, :half] - mean_first[:, None]
    xc_second = x[:, half:] - mean_second[:, None]
    var_first = std_first * std_first + 1e-8
    var_second = std_second * std_second + 1e-8
    acf1_first = (xc_first[:, :-1] * xc_first[:, 1:]).mean(axis=1) / var_first
    acf1_second = (xc_second[:, :-1] * xc_second[:, 1:]).mean(axis=1) / var_second
    acf1_diff_half = acf1_first - acf1_second

    feat[:, 0] = mean
    feat[:, 1] = std
    feat[:, 2] = min_
    feat[:, 3] = max_
    feat[:, 4] = range_
    feat[:, 5] = mean_abs_diff1
    feat[:, 6] = max_abs_diff1
    feat[:, 7] = mean_abs_diff2
    feat[:, 8] = peaks
    feat[:, 9:17] = acf
    feat[:, 17] = mean_diff_half
    feat[:, 18] = std_diff_half
    feat[:, 19] = acf1_diff_half
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X)
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0) + 1e-8
    Z = (Z - f_mean) / f_std

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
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

    out = struct.pack("<2i", MAGIC, N_FEATURES)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-based logistic regression inference for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x414E4F4D), n_features(20), mean[20], std[20], W[20*2], b[2]. */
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

static void compute_features(const unsigned char *x, float *feat,
                             const float *f_mean, const float *f_std) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v; sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean * mean) + 1e-8f;
    float range = maxv - minv;

    float mean_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf((float)x[i + 1] - (float)x[i]);
        mean_abs_diff1 += d;
        if (d > max_abs_diff1) max_abs_diff1 = d;
    }
    mean_abs_diff1 /= 63.0f;

    float mean_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf((float)x[i + 2] - 2.0f * (float)x[i + 1] + (float)x[i]);
        mean_abs_diff2 += d;
    }
    mean_abs_diff2 /= 62.0f;

    int peaks = 0;
    for (int i = 1; i < 63; i++)
        if (x[i] > x[i - 1] && x[i] > x[i + 1]) peaks++;

    float centered[64];
    for (int i = 0; i < 64; i++) centered[i] = (float)x[i] - mean;
    float var = std * std;
    float acf[8];
    for (int lag = 1; lag <= 8; lag++) {
        float cov = 0.0f;
        for (int i = 0; i < 64 - lag; i++) cov += centered[i] * centered[i + lag];
        cov /= (64 - lag);
        acf[lag - 1] = cov / var;
    }

    float sum_first = 0.0f, sum2_first = 0.0f, sum_second = 0.0f, sum2_second = 0.0f;
    for (int i = 0; i < 32; i++) { sum_first += x[i]; sum2_first += (float)x[i] * x[i]; }
    for (int i = 32; i < 64; i++) { sum_second += x[i]; sum2_second += (float)x[i] * x[i]; }
    float mean_first = sum_first / 32.0f;
    float mean_second = sum_second / 32.0f;
    float std_first = sqrtf(sum2_first / 32.0f - mean_first * mean_first) + 1e-8f;
    float std_second = sqrtf(sum2_second / 32.0f - mean_second * mean_second) + 1e-8f;
    float mean_diff_half = mean_first - mean_second;
    float std_diff_half = std_first - std_second;

    float cov_first = 0.0f, cov_second = 0.0f;
    for (int i = 0; i < 31; i++) cov_first += ((float)x[i] - mean_first) * ((float)x[i + 1] - mean_first);
    for (int i = 32; i < 63; i++) cov_second += ((float)x[i] - mean_second) * ((float)x[i + 1] - mean_second);
    cov_first /= 31.0f; cov_second /= 31.0f;
    float acf1_first = cov_first / (std_first * std_first);
    float acf1_second = cov_second / (std_second * std_second);
    float acf1_diff_half = acf1_first - acf1_second;

    float raw[20] = {
        mean, std, minv, maxv, range,
        mean_abs_diff1, max_abs_diff1, mean_abs_diff2, (float)peaks,
        acf[0], acf[1], acf[2], acf[3], acf[4], acf[5], acf[6], acf[7],
        mean_diff_half, std_diff_half, acf1_diff_half
    };
    for (int i = 0; i < 20; i++) feat[i] = (raw[i] - f_mean[i]) / f_std[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    int n_feat = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (magic != 0x414E4F4D || n_feat != 20) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 8 + 20 * 4 * 4 + 20 * 2 * 4 + 2 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(wb + 8);
    const float *f_std = f_mean + 20;
    const float *W = f_std + 20;
    const float *b = W + 20 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, f_mean, f_std);
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < 20; j++) {
            score[0] += feat[j] * W[j * 2 + 0];
            score[1] += feat[j] * W[j * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```