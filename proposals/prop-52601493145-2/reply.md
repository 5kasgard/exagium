```hypothesis
Family: label-stat (statistical features + logistic regression). The 64-byte windows are noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. A linear model on globally z-scored bytes cannot easily detect a single-sample spike (normalized away) or a mid-window level shift (requires precise weight pattern). Hand-crafted per-window statistics (mean, std, half-window mean diff, max median deviation, autocorrelations, difference stats) directly target these anomalies. Logistic regression on ~15 standardized features should beat raw-byte linear at similar inference cost (O(64) feature extraction + 15x2 dot product). Failure would show dev accuracy ≤ label-linear, meaning raw bytes already suffice or features are insufficient.
```
```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (15): mean, std, min, max, median, half_mean_diff, max_abs_dev_median,
autocorr_lag1, autocorr_lag2, zero_crossings_diff, mean_abs_diff, std_diff,
max_abs_diff, mean_abs_diff2, energy_high_freq.
Exports: magic 0x54415453, n_feat, H=0, C, feat_mean[n_feat], feat_std[n_feat], W[n_feat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54415453  # "STAT" little-endian
N_FEAT = 15

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (64,) uint8
    x = x.astype(np.float32)
    n = 64
    half = n // 2
    mean = x.mean()
    std = x.std()
    if std == 0:
        std = 1.0
    mn = x.min()
    mx = x.max()
    med = np.median(x)
    level_shift = x[:half].mean() - x[half:].mean()
    spike = np.abs(x - med).max()
    # autocorr lag 1
    if std > 0:
        ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]
        ac2 = np.corrcoef(x[:-2], x[2:])[0, 1]
    else:
        ac1 = ac2 = 0.0
    diff = np.diff(x)
    zc = ((diff[:-1] * diff[1:]) < 0).sum()
    mad1 = np.abs(diff).mean()
    std1 = diff.std()
    mxd = np.abs(diff).max()
    diff2 = np.diff(diff)
    mad2 = np.abs(diff2).mean()
    ehf = (diff2 ** 2).sum()
    return np.array([mean, std, mn, mx, med, level_shift, spike, ac1, ac2, zc, mad1, std1, mxd, mad2, ehf], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # extract features
    Z = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        Z[i] = extract_features(X_bytes[i])
    # standardize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    # logistic regression (H=0)
    rng = np.random.default_rng(SEED)
    k = N_FEAT
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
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
    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, 0, C)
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
 * Input records: 64 bytes each. Output: 1 byte class (0/1).
 * Weights format: magic 0x54415453, n_feat, H=0, C,
 *   feat_mean[n_feat], feat_std[n_feat], W[n_feat][C], b[C] (all float32 LE). */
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

/* compute 15 features from 64 uint8_t samples */
static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    float mean = sum / 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);
    if (std == 0.0f) std = 1.0f;
    float mn = xf[0], mx = xf[0];
    for (int i = 1; i < 64; i++) { if (xf[i] < mn) mn = xf[i]; if (xf[i] > mx) mx = xf[i]; }
    /* median: simple sort of 64 elements */
    float sorted[64];
    memcpy(sorted, xf, 64 * sizeof(float));
    for (int i = 0; i < 63; i++)
        for (int j = i + 1; j < 64; j++)
            if (sorted[j] < sorted[i]) { float t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    float med = (sorted[31] + sorted[32]) * 0.5f;
    /* half mean diff */
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += xf[i];
    for (int i = 32; i < 64; i++) sum2 += xf[i];
    float level_shift = sum1 / 32.0f - sum2 / 32.0f;
    /* max abs dev from median */
    float spike = 0.0f;
    for (int i = 0; i < 64; i++) { float d = fabsf(xf[i] - med); if (d > spike) spike = d; }
    /* autocorr lag 1, lag 2 */
    float ac1 = 0.0f, ac2 = 0.0f;
    if (std > 0.0f) {
        float cov1 = 0.0f, cov2 = 0.0f;
        for (int i = 0; i < 63; i++) cov1 += (xf[i] - mean) * (xf[i + 1] - mean);
        for (int i = 0; i < 62; i++) cov2 += (xf[i] - mean) * (xf[i + 2] - mean);
        ac1 = cov1 / (63.0f * var);
        ac2 = cov2 / (62.0f * var);
    }
    /* differences */
    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = xf[i + 1] - xf[i];
    int zc = 0;
    for (int i = 0; i < 62; i++) if (diff[i] * diff[i + 1] < 0.0f) zc++;
    float mad1 = 0.0f, mxd = 0.0f, sum_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(diff[i]);
        mad1 += ad;
        sum_diff += diff[i];
        if (ad > mxd) mxd = ad;
    }
    mad1 /= 63.0f;
    float mean_diff = sum_diff / 63.0f;
    float var_diff = 0.0f;
    for (int i = 0; i < 63; i++) { float d = diff[i] - mean_diff; var_diff += d * d; }
    float std1 = sqrtf(var_diff / 63.0f);
    /* second differences */
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i + 1] - diff[i];
    float mad2 = 0.0f, ehf = 0.0f;
    for (int i = 0; i < 62; i++) {
        float ad = fabsf(diff2[i]);
        mad2 += ad;
        ehf += diff2[i] * diff2[i];
    }
    mad2 /= 62.0f;
    /* store features in fixed order */
    feat[0] = mean;
    feat[1] = std;
    feat[2] = mn;
    feat[3] = mx;
    feat[4] = med;
    feat[5] = level_shift;
    feat[6] = spike;
    feat[7] = ac1;
    feat[8] = ac2;
    feat[9] = (float)zc;
    feat[10] = mad1;
    feat[11] = std1;
    feat[12] = mxd;
    feat[13] = mad2;
    feat[14] = ehf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54415453) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = (int)hd[1], H = (int)hd[2], C = (int)hd[3];
    if (n_feat != 15 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < C; c++) score[c] += z * W[f * C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```