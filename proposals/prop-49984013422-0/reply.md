```hypothesis
Family: label-stats. Extract 20 handcrafted temporal statistics (mean, std, min, max, median, range, MAD, zero crossings, diff stats, autocorr, peaks, skew, kurtosis, energy, percentiles) from each 64-byte window, normalize, and train a logistic regression. This captures anomaly signatures (spikes, level shifts, frequency changes) that per-byte linear models miss. If dev accuracy does not exceed label-linear by >1%, the features are insufficient.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_stats(x):  # x: 64 uint8
    x = x.astype(np.float32)
    mean = x.mean()
    std = x.std()
    mn = x.min()
    mx = x.max()
    median = np.median(x)
    rng = mx - mn
    mad = np.mean(np.abs(x - mean))
    xc = x - mean
    zero_cross = np.sum((xc[:-1] * xc[1:]) < 0)
    diff1 = np.abs(np.diff(x))
    mean_abs_diff1 = diff1.mean()
    max_abs_diff1 = diff1.max()
    diff2 = np.diff(x, n=2)
    mean_diff2 = diff2.mean()
    max_abs_diff2 = np.abs(diff2).max()
    if std > 0:
        acf1 = np.sum((x[:-1] - mean) * (x[1:] - mean)) / ((len(x) - 1) * std**2)
        acf2 = np.sum((x[:-2] - mean) * (x[2:] - mean)) / ((len(x) - 2) * std**2)
    else:
        acf1 = acf2 = 0.0
    peaks = np.sum((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]))
    if std > 0:
        skew = np.mean(((x - mean) / std)**3)
        kurt = np.mean(((x - mean) / std)**4) - 3.0
    else:
        skew = kurt = 0.0
    energy = np.sum(x**2)
    q25 = np.percentile(x, 25)
    q75 = np.percentile(x, 75)
    iqr = q75 - q25
    return np.array([mean, std, mn, mx, median, rng, mad, zero_cross,
                     mean_abs_diff1, max_abs_diff1, mean_diff2, max_abs_diff2,
                     acf1, acf2, peaks, skew, kurt, energy, q25, q75, iqr], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    F = np.stack([compute_stats(X_bytes[i]) for i in range(n)])  # n x 20
    rng = np.random.default_rng(SEED)
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std
    k = Z.shape[1]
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
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    magic = 0x53544154  # 'STAT'
    out = struct.pack("<3i", magic, k, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
static void sort_floats(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

/* compute 20 statistics from 64 bytes, store in stats[20] */
static void compute_stats(const unsigned char *x, float *stats) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += f[i];
    float mean = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = f[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float mn = f[0], mx = f[0];
    for (int i = 1; i < 64; i++) {
        if (f[i] < mn) mn = f[i];
        if (f[i] > mx) mx = f[i];
    }
    float rng = mx - mn;

    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf(f[i] - mean);
    mad /= 64.0f;

    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = f[i] - mean;
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i + 1] < 0) zero_cross++;

    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = fabsf(f[i + 1] - f[i]);
    float mean_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean_abs_diff1 += diff1[i];
        if (diff1[i] > max_abs_diff1) max_abs_diff1 = diff1[i];
    }
    mean_abs_diff1 /= 63.0f;

    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = f[i + 2] - 2.0f * f[i + 1] + f[i];
    float mean_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        mean_diff2 += diff2[i];
        float ad = fabsf(diff2[i]);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    mean_diff2 /= 62.0f;

    float acf1 = 0.0f, acf2 = 0.0f;
    if (std > 0.0f) {
        for (int i = 0; i < 63; i++) acf1 += xc[i] * xc[i + 1];
        acf1 /= (63.0f * std * std);
        for (int i = 0; i < 62; i++) acf2 += xc[i] * xc[i + 2];
        acf2 /= (62.0f * std * std);
    }

    int peaks = 0;
    for (int i = 1; i < 63; i++) if (f[i] > f[i - 1] && f[i] > f[i + 1]) peaks++;

    float skew = 0.0f, kurt = 0.0f;
    if (std > 0.0f) {
        for (int i = 0; i < 64; i++) {
            float z = (f[i] - mean) / std;
            skew += z * z * z;
            kurt += z * z * z * z;
        }
        skew /= 64.0f;
        kurt = kurt / 64.0f - 3.0f;
    }

    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += f[i] * f[i];

    float sorted[64];
    memcpy(sorted, f, 64 * sizeof(float));
    sort_floats(sorted, 64);
    float median = (sorted[31] + sorted[32]) * 0.5f;
    /* numpy linear interpolation percentile: index = q * (n-1) */
    float idx25 = 0.25f * 63.0f;
    int i25 = (int)idx25;
    float w25 = idx25 - i25;
    float q25 = sorted[i25] + w25 * (sorted[i25 + 1] - sorted[i25]);
    float idx75 = 0.75f * 63.0f;
    int i75 = (int)idx75;
    float w75 = idx75 - i75;
    float q75 = sorted[i75] + w75 * (sorted[i75 + 1] - sorted[i75]);
    float iqr = q75 - q25;

    stats[0] = mean;
    stats[1] = std;
    stats[2] = mn;
    stats[3] = mx;
    stats[4] = median;
    stats[5] = rng;
    stats[6] = mad;
    stats[7] = (float)zero_cross;
    stats[8] = mean_abs_diff1;
    stats[9] = max_abs_diff1;
    stats[10] = mean_diff2;
    stats[11] = max_abs_diff2;
    stats[12] = acf1;
    stats[13] = acf2;
    stats[14] = (float)peaks;
    stats[15] = skew;
    stats[16] = kurt;
    stats[17] = energy;
    stats[18] = q25;
    stats[19] = q75;
    /* iqr not stored separately; we have 20 features exactly */
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int num_features = hd[1], C = hd[2];
    if (num_features != 20 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 20L * 4 * 2 + 20L * 2 * 4 + 2L * 4; /* magic+2int, mean, std, W, b */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + 20;
    const float *W = feat_std + 20; /* 20 x 2 row-major */
    const float *b = W + 20 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float stats[20], norm_stats[20], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_stats(xi, stats);
        for (int j = 0; j < 20; j++) norm_stats[j] = (stats[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < 2; c++) {
            float acc = b[c];
            for (int j = 0; j < 20; j++) acc += norm_stats[j] * W[j * 2 + c];
            scores[c] = acc;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```