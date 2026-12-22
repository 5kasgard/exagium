```hypothesis
The anomalies (spike, level shift, frequency change) create distinct signatures in temporal derivatives and local statistics that per-byte linear models miss. A logistic regression on 14 hand-crafted temporal features (moments, differences, zero-crossings, half-window contrasts, autocorrelations) captures these patterns with minimal compute. Failure would show as dev accuracy ≤ label-linear (~0.95) or inference cost > 500 cycles/item.
```

```python
"""label-temporal: logistic regression on hand-crafted temporal features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: mean, std, diff1 mean/std/maxabs/zc, diff2 mean/std/maxabs/zc, half-window mean/std diff, autocorr lag1/2.
Exported: magic 0x54454D50, n_feat, n_class; float32 feat_mean[n_feat], feat_std[n_feat], weight[n_feat][n_class], bias[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # 'TEMP'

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
    feats = np.zeros((n, 14), dtype=np.float32)
    # 0: mean, 1: std
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    feats[:, 2] = d1.mean(axis=1)
    feats[:, 3] = d1.std(axis=1)
    feats[:, 4] = np.abs(d1).max(axis=1)
    # zero crossings of d1
    d1_sign = np.sign(d1)
    zc1 = ((d1_sign[:, 1:] * d1_sign[:, :-1]) < 0).sum(axis=1)
    feats[:, 5] = zc1.astype(np.float32)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    feats[:, 6] = d2.mean(axis=1)
    feats[:, 7] = d2.std(axis=1)
    feats[:, 8] = np.abs(d2).max(axis=1)
    d2_sign = np.sign(d2)
    zc2 = ((d2_sign[:, 1:] * d2_sign[:, :-1]) < 0).sum(axis=1)
    feats[:, 9] = zc2.astype(np.float32)
    # half-window contrasts
    half = 32
    mean_first = x[:, :half].mean(axis=1)
    mean_second = x[:, half:].mean(axis=1)
    feats[:, 10] = mean_first - mean_second
    std_first = x[:, :half].std(axis=1)
    std_second = x[:, half:].std(axis=1)
    feats[:, 11] = std_first - std_second
    # autocorrelations lag 1, 2
    xc = x - feats[:, 0:1]
    var = (xc * xc).sum(axis=1) + 1e-8
    feats[:, 12] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / var
    feats[:, 13] = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / var
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Z = extract_features(X)
    n, k = Z.shape
    assert k == 14
    # normalize features
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std < 1e-6] = 1.0
    Z = (Z - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grads = [(z.T @ probs / len(yy) + L2 * W).astype(np.float32),
                     probs.sum(axis=0).astype(np.float32) / len(yy)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    out = struct.pack("<3i", MAGIC, k, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-temporal inference: ./infer weights.bin in.rec N
 * Computes 14 temporal features from 64-byte window, normalizes, linear classification. */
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
    if (nw < 12 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (k != 14 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * (2 * k + k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + k;
    const float *W         = feat_std  + k;
    const float *b         = W + k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[14], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, rec_len); return 3; }

        // compute features on uint8 directly
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) { float v = xi[j]; sum += v; sum2 += v * v; }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        if (std < 1e-6f) std = 1.0f;

        f[0] = mean; f[1] = std;

        // first differences
        float d1[63], d1_sum = 0.0f, d1_sum2 = 0.0f, d1_maxabs = 0.0f;
        for (int j = 0; j < 63; j++) {
            float v = (float)xi[j+1] - (float)xi[j];
            d1[j] = v; d1_sum += v; d1_sum2 += v * v;
            float av = v >= 0 ? v : -v; if (av > d1_maxabs) d1_maxabs = av;
        }
        float d1_mean = d1_sum / 63.0f;
        float d1_std = sqrtf(d1_sum2 / 63.0f - d1_mean * d1_mean);
        f[2] = d1_mean; f[3] = d1_std; f[4] = d1_maxabs;
        // zero crossings d1
        int zc1 = 0;
        for (int j = 1; j < 63; j++) if (d1[j] * d1[j-1] < 0) zc1++;
        f[5] = (float)zc1;

        // second differences
        float d2[62], d2_sum = 0.0f, d2_sum2 = 0.0f, d2_maxabs = 0.0f;
        for (int j = 0; j < 62; j++) {
            float v = d1[j+1] - d1[j];
            d2[j] = v; d2_sum += v; d2_sum2 += v * v;
            float av = v >= 0 ? v : -v; if (av > d2_maxabs) d2_maxabs = av;
        }
        float d2_mean = d2_sum / 62.0f;
        float d2_std = sqrtf(d2_sum2 / 62.0f - d2_mean * d2_mean);
        f[6] = d2_mean; f[7] = d2_std; f[8] = d2_maxabs;
        int zc2 = 0;
        for (int j = 1; j < 62; j++) if (d2[j] * d2[j-1] < 0) zc2++;
        f[9] = (float)zc2;

        // half-window contrasts
        float sum_first = 0.0f, sum2_first = 0.0f, sum_second = 0.0f, sum2_second = 0.0f;
        for (int j = 0; j < 32; j++) { float v = xi[j]; sum_first += v; sum2_first += v * v; }
        for (int j = 32; j < 64; j++) { float v = xi[j]; sum_second += v; sum2_second += v * v; }
        float mean_first = sum_first / 32.0f, mean_second = sum_second / 32.0f;
        float std_first = sqrtf(sum2_first / 32.0f - mean_first * mean_first);
        float std_second = sqrtf(sum2_second / 32.0f - mean_second * mean_second);
        f[10] = mean_first - mean_second;
        f[11] = std_first - std_second;

        // autocorrelations lag 1, 2
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = (float)xi[j] - mean;
        float var = 0.0f; for (int j = 0; j < 64; j++) var += xc[j] * xc[j];
        var += 1e-8f;
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
        f[12] = ac1 / var; f[13] = ac2 / var;

        // normalize and classify
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < k; j++) {
            float z = (f[j] - feat_mean[j]) / feat_std[j];
            for (int c = 0; c < C; c++) scores[c] += z * W[j * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```