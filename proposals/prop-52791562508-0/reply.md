```hypothesis
Family: label-statlinear. A linear model on 20 handcrafted statistical features (mean, std, min, max, range, 1st/2nd difference stats, spike counts, and autocorrelations up to lag 5) computed from the de-quantized 64-sample window. These features directly capture the three anomaly types: spikes (via max/min and spike counts), level shifts (via mean and range), and frequency changes (via autocorrelations). If dev accuracy does not exceed label-linear, the raw per-byte representation is already sufficient or the features lack discriminative power.
```
```python
"""label-statlinear: linear model on statistical features of 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C31  # "LTS1"
N_FEAT = 20
N_CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """Convert 64 uint8 bytes to float64 array using inverse of (x+4)/8*255 clipped."""
    return (bytes_arr.astype(np.float64) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 20) float64 features."""
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float64)
    for i in range(n):
        x = dequantize(X_bytes[i])
        mu = x.mean()
        sd = x.std(ddof=0)
        if sd == 0:
            sd = 1.0
        diff1 = x[1:] - x[:-1]
        diff2 = diff1[1:] - diff1[:-1]
        # 0: mean
        feats[i, 0] = mu
        # 1: std
        feats[i, 1] = sd
        # 2: max
        feats[i, 2] = x.max()
        # 3: min
        feats[i, 3] = x.min()
        # 4: range
        feats[i, 4] = feats[i, 2] - feats[i, 3]
        # 5: mean diff1
        feats[i, 5] = diff1.mean()
        # 6: std diff1
        feats[i, 6] = diff1.std(ddof=0)
        # 7: max diff1
        feats[i, 7] = diff1.max()
        # 8: min diff1
        feats[i, 8] = diff1.min()
        # 9: mean diff2
        feats[i, 9] = diff2.mean()
        # 10: std diff2
        feats[i, 10] = diff2.std(ddof=0)
        # 11: max diff2
        feats[i, 11] = diff2.max()
        # 12: min diff2
        feats[i, 12] = diff2.min()
        # 13: spike count high (> mu + 3*sd)
        feats[i, 13] = np.sum(x > mu + 3 * sd)
        # 14: spike count low (< mu - 3*sd)
        feats[i, 14] = np.sum(x < mu - 3 * sd)
        # 15-19: autocorrelations at lags 1..5
        xc = x - mu
        var = sd * sd
        for lag in range(1, 6):
            if lag < len(x):
                ac = np.sum(xc[:-lag] * xc[lag:]) / ((len(x) - lag) * var)
            else:
                ac = 0.0
            feats[i, 14 + lag] = ac
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASSES
    # Compute features
    Z = compute_features(X_bytes)  # (n, 20) float64
    # Normalize features (z-score per feature)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    Z_norm = ((Z - mu) / sd).astype(np.float32)
    n, k = Z_norm.shape
    assert k == N_FEAT
    rng = np.random.default_rng(SEED)
    # Linear model: W (k, C), b (C)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            # Softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Pack weights: magic, n_feat, n_classes, mu[20], sd[20], W[20*2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-statlinear infer: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0/1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], n_classes = hd[2];
    if (n_feat != 20 || n_classes != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (2 * n_feat + n_feat * n_classes + n_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + n_feat;
    const float *W = sd + n_feat;
    const float *b = W + n_feat * n_classes;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Dequantize to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        // Compute features
        float sum = 0.0f, sum2 = 0.0f, mx = -1e9f, mn = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v > mx) mx = v; if (v < mn) mn = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = sqrtf(var > 0 ? var : 1.0f);
        feat[0] = mean; feat[1] = std; feat[2] = mx; feat[3] = mn; feat[4] = mx - mn;
        // diff1
        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = xf[j+1] - xf[j];
        float sum_d1 = 0.0f, sum2_d1 = 0.0f, mx_d1 = -1e9f, mn_d1 = 1e9f;
        for (int j = 0; j < 63; j++) {
            float v = diff1[j];
            sum_d1 += v; sum2_d1 += v * v;
            if (v > mx_d1) mx_d1 = v; if (v < mn_d1) mn_d1 = v;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = sum2_d1 / 63.0f - mean_d1 * mean_d1;
        feat[5] = mean_d1; feat[6] = sqrtf(var_d1 > 0 ? var_d1 : 1.0f); feat[7] = mx_d1; feat[8] = mn_d1;
        // diff2
        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        float sum_d2 = 0.0f, sum2_d2 = 0.0f, mx_d2 = -1e9f, mn_d2 = 1e9f;
        for (int j = 0; j < 62; j++) {
            float v = diff2[j];
            sum_d2 += v; sum2_d2 += v * v;
            if (v > mx_d2) mx_d2 = v; if (v < mn_d2) mn_d2 = v;
        }
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = sum2_d2 / 62.0f - mean_d2 * mean_d2;
        feat[9] = mean_d2; feat[10] = sqrtf(var_d2 > 0 ? var_d2 : 1.0f); feat[11] = mx_d2; feat[12] = mn_d2;
        // spike counts
        int cnt_hi = 0, cnt_lo = 0;
        float thr_hi = mean + 3.0f * std;
        float thr_lo = mean - 3.0f * std;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > thr_hi) cnt_hi++;
            if (xf[j] < thr_lo) cnt_lo++;
        }
        feat[13] = (float)cnt_hi; feat[14] = (float)cnt_lo;
        // autocorrelations lags 1..5
        for (int lag = 1; lag <= 5; lag++) {
            float ac = 0.0f;
            int denom = 64 - lag;
            if (denom > 0 && var > 0) {
                for (int j = 0; j < denom; j++) ac += (xf[j] - mean) * (xf[j+lag] - mean);
                ac /= denom * var;
            }
            feat[14 + lag] = ac;
        }
        // Normalize features
        for (int f = 0; f < 20; f++) feat[f] = (feat[f] - mu[f]) / sd[f];
        // Linear scores
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int f = 0; f < 20; f++) s += feat[f] * W[f * 2 + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```