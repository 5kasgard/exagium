```hypothesis
Family: tsfeat-linear (time-series features + linear classifier). The anomalies (spike, level shift, frequency change) have distinct signatures in difference, autocorrelation, and local-statistic domains. Hand-crafted features capturing these (16 features: mean, var, diff1/2 stats, zero-crossings, autocorr lags 1-3, half-window means, min/max, outlier count) fed to a linear classifier should exceed 0.98 accuracy at ~3000 insn/item. Failure: accuracy ≤ 0.975 or cost > 5000 insn/item.
```
```python
"""tsfeat-linear: time-series features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (16): mean, var, max|diff1|, mean|diff1|, std|diff1|, max|diff2|, mean|diff2|,
zero-crossings, autocorr lag1/2/3, mean_first32-mean_last32, mean_first16-mean_last16,
min, max, outlier_count (|x-mean|>2*std). Logistic regression with Adam, deterministic."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # "TSFL"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, 16), dtype=np.float32)
    # 0: mean, 1: variance
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.var(axis=1)
    # first differences
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    feats[:, 2] = abs_diff1.max(axis=1)
    feats[:, 3] = abs_diff1.mean(axis=1)
    feats[:, 4] = abs_diff1.std(axis=1)
    # second differences
    diff2 = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    feats[:, 5] = abs_diff2.max(axis=1)
    feats[:, 6] = abs_diff2.mean(axis=1)
    # 7: zero crossings of centered signal
    centered = x - x.mean(axis=1, keepdims=True)
    signs = np.sign(centered)
    signs[signs == 0] = 1
    zc = (signs[:, 1:] != signs[:, :-1]).sum(axis=1)
    feats[:, 7] = zc.astype(np.float32)
    # 8,9,10: autocorr lag 1,2,3
    for lag, col in [(1,8), (2,9), (3,10)]:
        num = (centered[:, :-lag] * centered[:, lag:]).sum(axis=1)
        den = (centered**2).sum(axis=1) + 1e-6
        feats[:, col] = num / den
    # 11: mean first32 - mean last32
    feats[:, 11] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 12: mean first16 - mean last16
    feats[:, 12] = x[:, :16].mean(axis=1) - x[:, 48:].mean(axis=1)
    # 13: min, 14: max
    feats[:, 13] = x.min(axis=1)
    feats[:, 14] = x.max(axis=1)
    # 15: outlier count |x-mean| > 2*std
    std = np.sqrt(feats[:, 1] + 1e-6)
    outliers = (np.abs(x - feats[:, 0:1]) > 2 * std[:, None]).sum(axis=1)
    feats[:, 15] = outliers.astype(np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 16
    Z = extract_features(X)
    # normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    n, k = Z.shape
    assert k == F
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ grad + L2 * W, grad.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, F, C, mu[F], sd[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* tsfeat-linear: time-series features + linear classifier.
 * ./infer weights.bin in.rec N  -> N output records (1 byte each: class 0/1) */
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

static void extract_features(const unsigned char *x, float *f) {
    // x: 64 bytes, f: 16 floats
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    f[0] = mean;
    f[1] = var > 0.0f ? var : 0.0f;

    // first differences
    float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f, sum_abs_diff1_sq = 0.0f;
    float prev = (float)x[0];
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i];
        float d = cur - prev;
        float ad = fabsf(d);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
        sum_abs_diff1 += ad;
        sum_abs_diff1_sq += ad * ad;
        prev = cur;
    }
    float mean_abs_diff1 = sum_abs_diff1 / 63.0f;
    float var_abs_diff1 = sum_abs_diff1_sq / 63.0f - mean_abs_diff1 * mean_abs_diff1;
    f[2] = max_abs_diff1;
    f[3] = mean_abs_diff1;
    f[4] = sqrtf(var_abs_diff1 > 0.0f ? var_abs_diff1 : 0.0f);

    // second differences
    float max_abs_diff2 = 0.0f, sum_abs_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d2 = (float)x[i] - 2.0f * (float)x[i-1] + (float)x[i-2];
        float ad2 = fabsf(d2);
        if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
        sum_abs_diff2 += ad2;
    }
    f[5] = max_abs_diff2;
    f[6] = sum_abs_diff2 / 62.0f;

    // zero crossings of centered signal
    int zc = 0;
    float c0 = (float)x[0] - mean;
    float s0 = (c0 >= 0.0f) ? 1.0f : -1.0f;
    for (int i = 1; i < 64; i++) {
        float ci = (float)x[i] - mean;
        float si = (ci >= 0.0f) ? 1.0f : -1.0f;
        if (si != s0) zc++;
        s0 = si;
    }
    f[7] = (float)zc;

    // autocorr lag 1,2,3
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) {
        float c = (float)x[i] - mean;
        denom += c * c;
    }
    denom += 1e-6f;
    for (int lag = 1; lag <= 3; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) {
            num += ((float)x[i] - mean) * ((float)x[i+lag] - mean);
        }
        f[7 + lag] = num / denom;
    }

    // mean first32 - mean last32
    float sum_f32 = 0.0f, sum_l32 = 0.0f;
    for (int i = 0; i < 32; i++) sum_f32 += (float)x[i];
    for (int i = 32; i < 64; i++) sum_l32 += (float)x[i];
    f[11] = sum_f32 / 32.0f - sum_l32 / 32.0f;

    // mean first16 - mean last16
    float sum_f16 = 0.0f, sum_l16 = 0.0f;
    for (int i = 0; i < 16; i++) sum_f16 += (float)x[i];
    for (int i = 48; i < 64; i++) sum_l16 += (float)x[i];
    f[12] = sum_f16 / 16.0f - sum_l16 / 16.0f;

    // min, max
    float vmin = 255.0f, vmax = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    f[13] = vmin;
    f[14] = vmax;

    // outlier count |x-mean| > 2*std
    float std = sqrtf(var + 1e-6f);
    float threshold = 2.0f * std;
    int outliers = 0;
    for (int i = 0; i < 64; i++) {
        if (fabsf((float)x[i] - mean) > threshold) outliers++;
    }
    f[15] = (float)outliers;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + (size_t)F * 4 * 2 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], znorm[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int j = 0; j < F; j++) znorm[j] = (feat[j] - mu[j]) / sd[j];
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < F; j++) {
            scores[0] += znorm[j] * W[j * C + 0];
            scores[1] += znorm[j] * W[j * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```