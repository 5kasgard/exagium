```hypothesis
Family: feat-stat (statistical features + logistic regression). The anomalies (spike, level shift, frequency change) manifest as distinct changes in signal statistics: spikes increase max |diff1| and kurtosis, level shifts change mean and low-frequency energy, frequency changes alter zero-crossing rate and autocorrelation. A small set of 15 hand-crafted features (mean, std, min, max, range, mean/max |diff1|, mean/max |diff2|, zero-crossings, lag-1 autocorrelation, energy, diff1 mean/std) captures these. Logistic regression on standardized features should beat per-position linear (0.9695) at ~500 instructions/item. Failure: if feature set misses the discriminative signal or standardization leaks dev data.
```
```python
"""feat-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (15 per window): mean, std, min, max, range, mean_abs_d1, max_abs_d1, mean_d1, std_d1, mean_abs_d2, max_abs_d2, zero_cross, autocorr1, energy, skew.
Standardized on train. Linear head trained with Adam (same hyperparams as label-linear).
Export: magic 0x46535431, n_feat, n_class; float32 feat_mean[n_feat], feat_std[n_feat], W[n_feat][n_class], b[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # 4: range
    f[:, 4] = f[:, 3] - f[:, 2]
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 5: mean |d1|
    f[:, 5] = np.abs(d1).mean(axis=1)
    # 6: max |d1|
    f[:, 6] = np.abs(d1).max(axis=1)
    # 7: mean d1
    f[:, 7] = d1.mean(axis=1)
    # 8: std d1
    f[:, 8] = d1.std(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    # 9: mean |d2|
    f[:, 9] = np.abs(d2).mean(axis=1)
    # 10: max |d2|
    f[:, 10] = np.abs(d2).max(axis=1)
    # 11: zero crossings of d1 (sign changes)
    s = np.sign(d1)
    f[:, 11] = (s[:, 1:] != s[:, :-1]).sum(axis=1)
    # 12: autocorr lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:, 12] = num / den
    # 13: energy (mean x^2)
    f[:, 13] = (x * x).mean(axis=1)
    # 14: skew of x
    xc = x - x.mean(axis=1, keepdims=True)
    m2 = (xc * xc).mean(axis=1)
    m3 = (xc * xc * xc).mean(axis=1)
    f[:, 14] = m3 / (m2 ** 1.5 + 1e-8)
    return f.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)  # (n, 15)
    n, k = F.shape
    assert k == N_FEAT

    # Standardize features on training data
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, n_feat, n_class, feat_mean, feat_std, W, b
    out = struct.pack("<3i", 0x46535431, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-stat infer: ./infer weights.bin in.rec N
 * Computes 15 statistical features per 64-byte window, standardizes, linear classification. */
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
    if (nw < 12 || hd[0] != 0x46535431) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 15 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * (2 * n_feat + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15], z[15], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Feature extraction
        // 0: mean, 1: std, 2: min, 3: max, 4: range
        float sum = 0.0f, sum2 = 0.0f, xmin = 255.0f, xmax = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float mean = sum / 64.0f;
        feat[0] = mean;
        feat[1] = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean * mean));
        feat[2] = xmin;
        feat[3] = xmax;
        feat[4] = xmax - xmin;

        // First differences
        float d1[63];
        float sum_abs_d1 = 0.0f, max_abs_d1 = 0.0f, sum_d1 = 0.0f, sum2_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j + 1] - xf[j];
            d1[j] = d;
            float ad = fabsf(d);
            sum_abs_d1 += ad;
            sum_d1 += d;
            sum2_d1 += d * d;
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        feat[5] = sum_abs_d1 / 63.0f;  // mean |d1|
        feat[6] = max_abs_d1;          // max |d1|
        feat[7] = sum_d1 / 63.0f;      // mean d1
        feat[8] = sqrtf(fmaxf(0.0f, sum2_d1 / 63.0f - feat[7] * feat[7])); // std d1

        // Second differences
        float sum_abs_d2 = 0.0f, max_abs_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = d1[j + 1] - d1[j];
            float ad = fabsf(d);
            sum_abs_d2 += ad;
            if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        feat[9] = sum_abs_d2 / 62.0f;  // mean |d2|
        feat[10] = max_abs_d2;         // max |d2|

        // 11: zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if ((d1[j] > 0 && d1[j + 1] < 0) || (d1[j] < 0 && d1[j + 1] > 0)) zc++;
        }
        feat[11] = (float)zc;

        // 12: autocorr lag 1
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) {
            float xm1 = xf[j] - mean;
            float xm2 = xf[j + 1] - mean;
            num += xm1 * xm2;
            den += xm1 * xm1;
        }
        den += xf[63] - mean; den *= xf[63] - mean; // wait, need full den
        // recompute den properly
        den = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xm = xf[j] - mean;
            den += xm * xm;
        }
        feat[12] = (den > 1e-8f) ? num / den : 0.0f;

        // 13: energy (mean x^2)
        feat[13] = sum2 / 64.0f;

        // 14: skew
        float m3 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xc = xf[j] - mean;
            m3 += xc * xc * xc;
        }
        m3 /= 64.0f;
        float m2 = feat[1] * feat[1];
        feat[14] = (m2 > 1e-8f) ? m3 / (m2 * sqrtf(m2)) : 0.0f;

        // Standardize and classify
        for (int f = 0; f < 15; f++) {
            z[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 15; f++) {
            score[0] += z[f] * W[f * 2 + 0];
            score[1] += z[f] * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```