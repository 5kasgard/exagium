```hypothesis
Family: anostat (anomaly statistics). Handcrafted time-series features (moments, differences, autocorrelations, zero-crossings, half-window splits) capture the three anomaly types (spike, level shift, frequency change) better than raw bytes. A logistic regression on ~20 features should exceed label-linear's 0.9695 accuracy at far lower inference cost (no per-byte tables, just 20 dot products). Failure: dev accuracy ≤ 0.9695 or feature extraction bugs cause infer.c crashes.
```
```python
"""anostat: anomaly detection via handcrafted time-series features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (20): mean, std, min, max, diff1_mean, diff1_std, diff1_maxabs,
diff2_mean, diff2_std, diff2_maxabs, acf1, acf2, acf3, acf4, zcr,
half_mean_diff, half_std_diff, peak_count, energy, skew.
Exports: magic(0x414E4F53), F=20, C=2, feat_mean[F], feat_std[F], W[F*C], b[C] (float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 20  # number of features
C = 2   # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """Convert uint8 bytes back to approximate float: (x/255)*8 - 4"""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32"""
    n = X_bytes.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        # 1-4: mean, std, min, max
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        # first differences
        d1 = x[1:] - x[:-1]
        feats[i, 4] = d1.mean()
        feats[i, 5] = d1.std()
        feats[i, 6] = np.abs(d1).max()
        # second differences
        d2 = x[2:] - 2*x[1:-1] + x[:-2]
        feats[i, 7] = d2.mean()
        feats[i, 8] = d2.std()
        feats[i, 9] = np.abs(d2).max()
        # autocorrelations at lags 1-4
        xc = x - x.mean()
        var = xc.var() + 1e-8
        for lag in range(1, 5):
            feats[i, 9 + lag] = (xc[:-lag] * xc[lag:]).mean() / var
        # zero crossing rate (after centering)
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[i, 14] = zc / 63.0
        # half-window mean/std diff
        half = 32
        feats[i, 15] = x[:half].mean() - x[half:].mean()
        feats[i, 16] = x[:half].std() - x[half:].std()
        # peak count (local maxima)
        peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
        feats[i, 17] = peaks / 62.0
        # energy (sum of squares)
        feats[i, 18] = (x * x).sum()
        # skew (third standardized moment)
        m3 = ((x - x.mean()) ** 3).mean()
        feats[i, 19] = m3 / (x.std() ** 3 + 1e-8)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert C == card["classes"]
    assert F == 20
    # extract features
    Z = extract_features(X_bytes)
    n, f = Z.shape
    assert f == F
    # standardize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            # gradients
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W.astype(np.float32), grad_b.astype(np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    # magic, F, C, feat_mean[F], feat_std[F], W[F*C], b[C]
    out = struct.pack("<3i", 0x414E4F53, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anostat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic(0x414E4F53), F=20, C=2, feat_mean[F], feat_std[F], W[F*C], b[C] (float32 LE). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F53) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 20 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(wb + 12);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[20], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize on the fly and compute features
        float xs[64];
        for (int j = 0; j < 64; j++) xs[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        // 0: mean, 1: std, 2: min, 3: max
        float sum = 0, sum2 = 0, mn = xs[0], mx = xs[0];
        for (int j = 0; j < 64; j++) { float v = xs[j]; sum += v; sum2 += v*v; if (v < mn) mn = v; if (v > mx) mx = v; }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = var > 0 ? sqrtf(var) : 1.0f;
        feats[0] = mean; feats[1] = std; feats[2] = mn; feats[3] = mx;
        // 4-6: diff1 mean, std, maxabs
        float d1_sum = 0, d1_sum2 = 0, d1_maxabs = 0;
        for (int j = 0; j < 63; j++) { float d = xs[j+1] - xs[j]; d1_sum += d; d1_sum2 += d*d; float ad = fabsf(d); if (ad > d1_maxabs) d1_maxabs = ad; }
        float d1_mean = d1_sum / 63.0f;
        float d1_var = d1_sum2 / 63.0f - d1_mean * d1_mean;
        feats[4] = d1_mean; feats[5] = d1_var > 0 ? sqrtf(d1_var) : 0.0f; feats[6] = d1_maxabs;
        // 7-9: diff2 mean, std, maxabs
        float d2_sum = 0, d2_sum2 = 0, d2_maxabs = 0;
        for (int j = 0; j < 62; j++) { float d = xs[j+2] - 2*xs[j+1] + xs[j]; d2_sum += d; d2_sum2 += d*d; float ad = fabsf(d); if (ad > d2_maxabs) d2_maxabs = ad; }
        float d2_mean = d2_sum / 62.0f;
        float d2_var = d2_sum2 / 62.0f - d2_mean * d2_mean;
        feats[7] = d2_mean; feats[8] = d2_var > 0 ? sqrtf(d2_var) : 0.0f; feats[9] = d2_maxabs;
        // 10-13: autocorr lag 1-4
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xs[j] - mean;
        float xc_var = var + 1e-8f;
        for (int lag = 1; lag <= 4; lag++) {
            float ac = 0;
            for (int j = 0; j < 64 - lag; j++) ac += xc[j] * xc[j+lag];
            feats[9 + lag] = ac / ((64 - lag) * xc_var);
        }
        // 14: zero crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j+1] < 0) zc++;
        feats[14] = zc / 63.0f;
        // 15: half mean diff, 16: half std diff
        float h1_sum = 0, h1_sum2 = 0, h2_sum = 0, h2_sum2 = 0;
        for (int j = 0; j < 32; j++) { float v = xs[j]; h1_sum += v; h1_sum2 += v*v; }
        for (int j = 32; j < 64; j++) { float v = xs[j]; h2_sum += v; h2_sum2 += v*v; }
        float h1_mean = h1_sum / 32.0f, h2_mean = h2_sum / 32.0f;
        float h1_var = h1_sum2 / 32.0f - h1_mean * h1_mean;
        float h2_var = h2_sum2 / 32.0f - h2_mean * h2_mean;
        feats[15] = h1_mean - h2_mean;
        feats[16] = (h1_var > 0 ? sqrtf(h1_var) : 0.0f) - (h2_var > 0 ? sqrtf(h2_var) : 0.0f);
        // 17: peak count
        int peaks = 0;
        for (int j = 1; j < 63; j++) if (xs[j] > xs[j-1] && xs[j] > xs[j+1]) peaks++;
        feats[17] = peaks / 62.0f;
        // 18: energy
        feats[18] = sum2;
        // 19: skew
        float m3 = 0;
        for (int j = 0; j < 64; j++) { float d = xs[j] - mean; m3 += d * d * d; }
        m3 /= 64.0f;
        feats[19] = m3 / (std * std * std + 1e-8f);
        // standardize
        for (int j = 0; j < F; j++) feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        // classify
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < F; j++) {
            scores[0] += feats[j] * W[(long)j * C + 0];
            scores[1] += feats[j] * W[(long)j * C + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```