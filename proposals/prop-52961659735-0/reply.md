```hypothesis
The anomaly types (spike, level shift, frequency change) manifest as distinct patterns in temporal derivatives and local statistics. A linear classifier on 10 handcrafted features (mean, std, range, max/mean absolute first/second differences, zero crossings, autocorrelation) should capture these patterns more efficiently than per-byte linear model, yielding higher accuracy at lower inference cost (10 features vs 64 bytes, fewer operations).
```
```python
"""label-feat-linear: linear classifier on handcrafted time-series features.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (10): mean, std, range, max|diff1|, max|diff2|, mean|diff1|, mean|diff2|, zero_crossings_diff1, autocorr_lag1.
All computation in float32 for bitwise reproducibility with infer.c."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # "FEL1"
N_FEAT = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x_uint8):
    """x_uint8: (64,) uint8 -> returns (10,) float32 features."""
    x = x_uint8.astype(np.float32)
    n = 64
    # 1. mean
    mean = x.mean()
    # 2. std (population)
    std = x.std()
    # 3. range
    r = x.max() - x.min()
    # first differences
    d1 = x[1:] - x[:-1]          # 63
    ad1 = np.abs(d1)
    # 4. max|diff1|
    max_ad1 = ad1.max()
    # 6. mean|diff1|
    mean_ad1 = ad1.mean()
    # second differences
    d2 = x[2:] - 2*x[1:-1] + x[:-2]  # 62
    ad2 = np.abs(d2)
    # 5. max|diff2|
    max_ad2 = ad2.max()
    # 7. mean|diff2|
    mean_ad2 = ad2.mean()
    # 8. zero crossings of d1
    zc = ((d1[1:] * d1[:-1]) < 0).sum()
    # 9. autocorrelation lag 1
    if std > 0:
        xc = x - mean
        acf1 = (xc[:-1] * xc[1:]).sum() / (xc * xc).sum()
    else:
        acf1 = 0.0
    # 10. (placeholder) could add skewness but keep 10 features; we'll use mean again? No, we have 9. Add median? Let's add median absolute deviation.
    # median absolute deviation (MAD)
    mad = np.median(np.abs(x - np.median(x)))
    feats = np.array([mean, std, r, max_ad1, max_ad2, mean_ad1, mean_ad2, zc, acf1, mad], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]
    # Compute features for all training samples
    X_feat = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_raw[i])
    # Standardize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X_feat - feat_mean) / feat_std
    # Logistic regression (linear)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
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
    # Write weights.bin
    # header: magic, n_feat, C
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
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

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];
    // 1. mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += f[i];
    mean /= 64.0f;
    // 2. std (population)
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = f[i] - mean; var += d * d; }
    var /= 64.0f;
    float std = sqrtf(var);
    // 3. range
    float minv = f[0], maxv = f[0];
    for (int i = 1; i < 64; i++) { if (f[i] < minv) minv = f[i]; if (f[i] > maxv) maxv = f[i]; }
    float range = maxv - minv;
    // first differences
    float d1[63], ad1[63];
    for (int i = 0; i < 63; i++) { d1[i] = f[i+1] - f[i]; ad1[i] = fabsf(d1[i]); }
    // 4. max|diff1|
    float max_ad1 = ad1[0];
    for (int i = 1; i < 63; i++) if (ad1[i] > max_ad1) max_ad1 = ad1[i];
    // 6. mean|diff1|
    float mean_ad1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_ad1 += ad1[i];
    mean_ad1 /= 63.0f;
    // second differences
    float d2[62], ad2[62];
    for (int i = 0; i < 62; i++) { d2[i] = f[i+2] - 2.0f*f[i+1] + f[i]; ad2[i] = fabsf(d2[i]); }
    // 5. max|diff2|
    float max_ad2 = ad2[0];
    for (int i = 1; i < 62; i++) if (ad2[i] > max_ad2) max_ad2 = ad2[i];
    // 7. mean|diff2|
    float mean_ad2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_ad2 += ad2[i];
    mean_ad2 /= 62.0f;
    // 8. zero crossings of d1
    int zc = 0;
    for (int i = 1; i < 63; i++) if (d1[i] * d1[i-1] < 0.0f) zc++;
    // 9. autocorrelation lag 1
    float acf1 = 0.0f;
    if (std > 0.0f) {
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 63; i++) num += (f[i] - mean) * (f[i+1] - mean);
        for (int i = 0; i < 64; i++) { float d = f[i] - mean; den += d * d; }
        acf1 = num / den;
    }
    // 10. median absolute deviation (MAD)
    // compute median of f
    float sorted[64];
    memcpy(sorted, f, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    float median = (sorted[31] + sorted[32]) * 0.5f;
    float abs_dev[64];
    for (int i = 0; i < 64; i++) abs_dev[i] = fabsf(f[i] - median);
    // median of abs_dev
    for (int i = 1; i < 64; i++) {
        float key = abs_dev[i];
        int j = i - 1;
        while (j >= 0 && abs_dev[j] > key) { abs_dev[j+1] = abs_dev[j]; j--; }
        abs_dev[j+1] = key;
    }
    float mad = (abs_dev[31] + abs_dev[32]) * 0.5f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = range;
    feat[3] = max_ad1;
    feat[4] = max_ad2;
    feat[5] = mean_ad1;
    feat[6] = mean_ad2;
    feat[7] = (float)zc;
    feat[8] = acf1;
    feat[9] = mad;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: 12 + 10*4*4 (mean,std,W,b) = 12 + 160 = 172
    if (nw != 12 + 4 * (n_feat * 2 + n_feat * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float *)(hd + 3);
    float *std = mean + n_feat;
    float *W = std + n_feat;
    float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // standardize and compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < n_feat; j++) {
            float z = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) scores[c] += z * W[j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```