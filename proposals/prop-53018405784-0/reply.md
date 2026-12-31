```hypothesis
Family: label-tsfeat (time-series statistical features + linear model).
Why: The anomalies are spike, level shift, and frequency change in a 64-sample sinusoid. Hand-crafted features (mean, std, range, first/second difference stats, half-window means, outlier counts, zero-crossings) directly capture these perturbations better than per-byte linear weights. A tiny linear model on 16 normalized features should beat the 64-d linear baseline and be faster at inference (16×2 vs 64×256 table lookups).
Failure signal: dev accuracy ≤ label-linear (once we have that number) or inference > 2× label-linear cycles.
```

```python
"""label-tsfeat: statistical features of 64-byte window + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  uint32 magic 0x54534631 ('TSF1')
  uint32 d=16, uint32 C=2
  float32 feature_mean[16], feature_std[16]
  float32 W[16*2], b[2]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # 'TSF1'
D_FEAT = 16
CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    f = np.zeros((n, D_FEAT), np.float32)
    x = X.astype(np.float32)
    # 0 mean, 1 std, 2 min, 3 max, 4 range
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    f[:, 4] = f[:, 3] - f[:, 2]
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    ad1 = np.abs(d1)
    f[:, 5] = ad1.mean(axis=1)          # mean |d1|
    f[:, 6] = ad1.max(axis=1)           # max |d1|
    # second differences
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]  # (n, 62)
    ad2 = np.abs(d2)
    f[:, 7] = ad2.mean(axis=1)          # mean |d2|
    f[:, 8] = ad2.max(axis=1)           # max |d2|
    # outlier counts (> mean ± 2 std)
    mean = f[:, 0:1]
    std = f[:, 1:2]
    f[:, 9] = (x > mean + 2 * std).sum(axis=1)
    f[:, 10] = (x < mean - 2 * std).sum(axis=1)
    # half-window means
    f[:, 11] = x[:, :32].mean(axis=1)
    f[:, 12] = x[:, 32:].mean(axis=1)
    f[:, 13] = f[:, 12] - f[:, 11]      # level shift indicator
    # zero-crossings of first difference
    sign = np.sign(d1)
    zc = ((sign[:, 1:] * sign[:, :-1]) < 0).sum(axis=1)
    f[:, 14] = zc.astype(np.float32)
    # std of first differences (frequency change proxy)
    f[:, 15] = d1.std(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    F = extract_features(X)  # (n, 16)
    # z-score features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    n, d = Z.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, CLASSES)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(CLASSES, np.float32)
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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<3I", MAGIC, D_FEAT, CLASSES)
    out += feat_mean.tobytes() + feat_std.tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54534631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (2 * d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + d;
    const float *W = feat_std + d;
    const float *b = W + d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[16], z[16], score[2];
    unsigned char rec[64], out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(rec, xi, 64);

        // --- feature extraction ---
        float sum = 0, sum2 = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) {
            float v = rec[j];
            sum += v; sum2 += v * v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx; f[4] = mx - mn;

        float d1_sum = 0, d1_max = 0, d2_sum = 0, d2_max = 0;
        float d1_prev = rec[1] - rec[0];
        d1_sum += fabsf(d1_prev);
        if (fabsf(d1_prev) > d1_max) d1_max = fabsf(d1_prev);
        int zc = 0;
        int outliers_hi = 0, outliers_lo = 0;
        float half1 = 0, half2 = 0;
        float d1_sq_sum = d1_prev * d1_prev;

        for (int j = 1; j < 64; j++) {
            float v = rec[j];
            if (j < 32) half1 += v; else half2 += v;
            if (v > mean + 2 * std) outliers_hi++;
            if (v < mean - 2 * std) outliers_lo++;
            if (j < 63) {
                float d1 = rec[j + 1] - v;
                float ad1 = fabsf(d1);
                d1_sum += ad1; d1_sq_sum += d1 * d1;
                if (ad1 > d1_max) d1_max = ad1;
                if (d1 * d1_prev < 0) zc++;
                d1_prev = d1;
                if (j < 62) {
                    float d2 = rec[j + 1] - 2 * v + rec[j - 1];
                    float ad2 = fabsf(d2);
                    d2_sum += ad2;
                    if (ad2 > d2_max) d2_max = ad2;
                }
            }
        }
        f[5] = d1_sum / 63.0f;      // mean |d1|
        f[6] = d1_max;              // max |d1|
        f[7] = d2_sum / 62.0f;      // mean |d2|
        f[8] = d2_max;              // max |d2|
        f[9] = (float)outliers_hi;
        f[10] = (float)outliers_lo;
        f[11] = half1 / 32.0f;
        f[12] = half2 / 32.0f;
        f[13] = f[12] - f[11];
        f[14] = (float)zc;
        f[15] = sqrtf(d1_sq_sum / 63.0f - (d1_sum / 63.0f) * (d1_sum / 63.0f)); // std of d1

        // normalize
        for (int j = 0; j < 16; j++) z[j] = (f[j] - feat_mean[j]) / feat_std[j];

        // linear score
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < 16; j++) {
            score[0] += z[j] * W[j * 2 + 0];
            score[1] += z[j] * W[j * 2 + 1];
        }
        out_byte = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```