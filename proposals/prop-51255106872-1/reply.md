```hypothesis
Family: label-temporal (linear classifier on handcrafted temporal features).
Why: Anomalies (spikes, level shifts, frequency changes) manifest as distinct temporal patterns (large derivatives, mean shifts, altered zero-crossings) that per-sample linear models miss. A fixed set of 16 global/windowed statistics captures these with O(64) compute.
Failure sign: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-temporal: linear classifier on 16 handcrafted temporal features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: mean, std, range, max|dev|, diff1 mean/std/max|·|, diff2 mean/std/max|·|,
          half-mean diff, half-std diff, zero-cross rate, tail proportions (2), lag-1 autocorr.
Exported: magic 0x54454D31, F=16, float32 feature_mean[F], feature_std[F], weight[F], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16
MAGIC = 0x54454D31  # "TEM1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (64,) uint8 -> (F,) float32
    x = x.astype(np.float32) - 128.0  # center
    n = x.shape[0]
    mu = x.mean()
    sd = x.std()
    if sd == 0:
        sd = 1.0
    rng = x.max() - x.min()
    max_dev = np.abs(x - mu).max()
    diff1 = x[1:] - x[:-1]          # 63
    diff2 = diff1[1:] - diff1[:-1]  # 62
    d1_mu, d1_sd = diff1.mean(), diff1.std()
    d1_max = np.abs(diff1).max()
    d2_mu, d2_sd = diff2.mean(), diff2.std()
    d2_max = np.abs(diff2).max()
    half = n // 2
    half_mu_diff = x[:half].mean() - x[half:].mean()
    half_sd_diff = x[:half].std() - x[half:].std()
    # zero-crossing rate of diff1
    zc = np.sum((diff1[:-1] * diff1[1:]) < 0) / (n - 2) if n > 2 else 0.0
    # tail proportions
    upper = np.sum(x > mu + 2 * sd) / n
    lower = np.sum(x < mu - 2 * sd) / n
    # lag-1 autocorrelation
    xc = x - mu
    acf1 = np.sum(xc[:-1] * xc[1:]) / ((n - 1) * sd * sd) if sd > 0 else 0.0
    feats = np.array([mu, sd, rng, max_dev,
                      d1_mu, d1_sd, d1_max,
                      d2_mu, d2_sd, d2_max,
                      half_mu_diff, half_sd_diff,
                      zc, upper, lower, acf1], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    n = X_bytes.shape[0]
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_bytes[i])

    # Standardize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (X_feat - feat_mean) / feat_std

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            # softmax gradient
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    out = struct.pack("<2i", MAGIC, F)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W[:, 1].astype("<f4").tobytes()  # weight for class 1 (class 0 weight is 0)
    out += struct.pack("<f", float(b[1] - b[0]))  # bias difference (class1 - class0)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Computes 16 temporal features, standardizes, linear score -> class 0/1. */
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
    float xc[64];
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i] - 128.0f;
        xc[i] = v;
        sum += v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mu = sum / 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = xc[i] - mu;
        sum2 += d * d;
    }
    float sd = sqrtf(sum2 / 64.0f);
    if (sd == 0.0f) sd = 1.0f;
    float rng = maxv - minv;
    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(xc[i] - mu);
        if (d > max_dev) max_dev = d;
    }
    // first diff
    float diff1[63];
    float d1_sum = 0.0f, d1_sum2 = 0.0f;
    float d1_max = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = xc[i+1] - xc[i];
        diff1[i] = d;
        d1_sum += d;
        float ad = fabsf(d);
        if (ad > d1_max) d1_max = ad;
    }
    float d1_mu = d1_sum / 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - d1_mu;
        d1_sum2 += d * d;
    }
    float d1_sd = sqrtf(d1_sum2 / 63.0f);
    // second diff
    float diff2[62];
    float d2_sum = 0.0f, d2_sum2 = 0.0f;
    float d2_max = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff1[i+1] - diff1[i];
        diff2[i] = d;
        d2_sum += d;
        float ad = fabsf(d);
        if (ad > d2_max) d2_max = ad;
    }
    float d2_mu = d2_sum / 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i] - d2_mu;
        d2_sum2 += d * d;
    }
    float d2_sd = sqrtf(d2_sum2 / 62.0f);
    // half stats
    float sum_h1 = 0.0f, sum2_h1 = 0.0f;
    float sum_h2 = 0.0f, sum2_h2 = 0.0f;
    for (int i = 0; i < 32; i++) {
        sum_h1 += xc[i];
        sum2_h1 += (xc[i] - mu) * (xc[i] - mu);
        sum_h2 += xc[i+32];
        sum2_h2 += (xc[i+32] - mu) * (xc[i+32] - mu);
    }
    float half_mu_diff = sum_h1/32.0f - sum_h2/32.0f;
    float half_sd_diff = sqrtf(sum2_h1/32.0f) - sqrtf(sum2_h2/32.0f);
    // zero-crossing rate of diff1
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        if (diff1[i] * diff1[i+1] < 0.0f) zc++;
    }
    float zc_rate = (float)zc / 62.0f;
    // tail proportions
    int upper = 0, lower = 0;
    float threshold_up = mu + 2.0f * sd;
    float threshold_low = mu - 2.0f * sd;
    for (int i = 0; i < 64; i++) {
        if (xc[i] > threshold_up) upper++;
        if (xc[i] < threshold_low) lower++;
    }
    float prop_up = (float)upper / 64.0f;
    float prop_low = (float)lower / 64.0f;
    // lag-1 autocorr
    float acf1_num = 0.0f;
    for (int i = 0; i < 63; i++) {
        acf1_num += (xc[i] - mu) * (xc[i+1] - mu);
    }
    float acf1 = acf1_num / (63.0f * sd * sd);

    feat[0] = mu; feat[1] = sd; feat[2] = rng; feat[3] = max_dev;
    feat[4] = d1_mu; feat[5] = d1_sd; feat[6] = d1_max;
    feat[7] = d2_mu; feat[8] = d2_sd; feat[9] = d2_max;
    feat[10] = half_mu_diff; feat[11] = half_sd_diff;
    feat[12] = zc_rate; feat[13] = prop_up; feat[14] = prop_low; feat[15] = acf1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 8 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1];
    if (F != 16) { fprintf(stderr, "bad feature count %d\n", F); return 3; }
    long expected = 8 + 4L * F * 3 + 4;  // magic, F, mean[F], std[F], weight[F], bias
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *feat_mean = (float *)(hd + 2);
    float *feat_std = feat_mean + F;
    float *weight = feat_std + F;
    float bias = *(weight + F);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        float score = bias;
        for (int j = 0; j < F; j++) {
            float standardized = (feat[j] - feat_mean[j]) / feat_std[j];
            score += standardized * weight[j];
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```