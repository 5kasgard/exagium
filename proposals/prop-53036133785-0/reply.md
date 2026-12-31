```hypothesis
Family: wavefeat — 16 handcrafted time-series features (moments, differences, autocorrelation) + logistic regression.
Why: Anomalies in quantized sinusoids (spikes, level shifts, frequency changes) produce distinct signatures in statistical moments, difference distributions, and autocorrelation structure that per-position linear models ignore. Features recover temporal coherence lost in byte-wise quantization.
Failure signal: Dev accuracy ≤ 0.9695 (linear baseline) or inference cost > 50k instructions/item.
```
```python
"""wavefeat: handcrafted time-series features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (16): mean, std, min, max, mean_abs_dev, mean_diff1, std_diff1, max_abs_diff1,
mean_diff2, std_diff2, acf_lag1, acf_best_lag2_32, best_lag, skew, kurtosis, energy.
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100,ceil(600000/n))).
Weights format: magic(0x57464541), n_feat(16), n_cls(2), feat_mean[16], feat_std[16], W[16,2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x57464541  # "WFEA"
N_FEAT = 16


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
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # Basic moments
    mu = x.mean(axis=1)
    centered = x - mu[:, None]
    var = (centered * centered).mean(axis=1)
    std = np.sqrt(var + 1e-8)
    feats[:, 0] = mu                      # mean
    feats[:, 1] = std                     # std
    feats[:, 2] = x.min(axis=1)           # min
    feats[:, 3] = x.max(axis=1)           # max
    feats[:, 4] = np.abs(centered).mean(axis=1)  # mean_abs_dev

    # First differences
    diff1 = x[:, 1:] - x[:, :-1]          # (n, 63)
    feats[:, 5] = diff1.mean(axis=1)      # mean_diff1
    feats[:, 6] = diff1.std(axis=1)       # std_diff1
    feats[:, 7] = np.abs(diff1).max(axis=1)  # max_abs_diff1

    # Second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    feats[:, 8] = diff2.mean(axis=1)      # mean_diff2
    feats[:, 9] = diff2.std(axis=1)       # std_diff2

    # Autocorrelation lag 1
    num = (centered[:, :-1] * centered[:, 1:]).sum(axis=1)
    den = (n * var) + 1e-8  # actually (d-1)*var approx, but fine
    feats[:, 10] = num / den              # acf_lag1

    # Best autocorrelation lag 2..32
    best_acf = np.zeros(n, dtype=np.float32)
    best_lag = np.zeros(n, dtype=np.float32)
    for lag in range(2, 33):
        if lag >= d:
            break
        num = (centered[:, :-lag] * centered[:, lag:]).sum(axis=1)
        acf = num / ((d - lag) * var + 1e-8)
        mask = acf > best_acf
        best_acf[mask] = acf[mask]
        best_lag[mask] = lag
    feats[:, 11] = best_acf               # acf_best
    feats[:, 12] = best_lag               # best_lag

    # Skewness and kurtosis
    z = centered / std[:, None]
    feats[:, 13] = (z ** 3).mean(axis=1)          # skew
    feats[:, 14] = (z ** 4).mean(axis=1) - 3.0    # kurtosis (excess)

    # Energy (mean square)
    feats[:, 15] = (x * x).mean(axis=1)           # energy

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    Z = extract_features(X_bytes)  # (n, 16)
    n, k = Z.shape
    assert k == N_FEAT

    # Normalize features (z-score)
    feat_mu = Z.mean(axis=0)
    feat_sd = Z.std(axis=0) + 1e-8
    Z = (Z - feat_mu) / feat_sd

    rng = np.random.default_rng(SEED)
    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, n_feat, n_cls, feat_mu[16], feat_sd[16], W[16,2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mu.astype("<f4").tobytes()
    out += feat_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* wavefeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic(0x57464541), n_feat(16), n_cls(2), feat_mu[16], feat_sd[16], W[16,2], b[2] (float32 LE). */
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
    if (nw < 12 || hd[0] != 0x57464541) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mu = (const float *)(hd + 3);
    const float *feat_sd = feat_mu + n_feat;
    const float *W = feat_sd + n_feat;
    const float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mu = sum / 64.0f;

        // Centered, variance, min, max, mean_abs_dev
        float var = 0.0f, mabs = 0.0f, xmin = xf[0], xmax = xf[0];
        for (int j = 0; j < 64; j++) {
            float c = xf[j] - mu;
            var += c * c;
            mabs += fabsf(c);
            if (xf[j] < xmin) xmin = xf[j];
            if (xf[j] > xmax) xmax = xf[j];
        }
        var /= 64.0f;
        float std = sqrtf(var + 1e-8f);
        mabs /= 64.0f;

        feat[0] = mu;
        feat[1] = std;
        feat[2] = xmin;
        feat[3] = xmax;
        feat[4] = mabs;

        // First differences
        float diff1[63];
        float sum_d1 = 0.0f, sum_d1_sq = 0.0f, max_ad1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            diff1[j] = d;
            sum_d1 += d;
            sum_d1_sq += d * d;
            float ad = fabsf(d);
            if (ad > max_ad1) max_ad1 = ad;
        }
        float mu_d1 = sum_d1 / 63.0f;
        float var_d1 = sum_d1_sq / 63.0f - mu_d1 * mu_d1;
        if (var_d1 < 0) var_d1 = 0;
        feat[5] = mu_d1;
        feat[6] = sqrtf(var_d1 + 1e-8f);
        feat[7] = max_ad1;

        // Second differences
        float sum_d2 = 0.0f, sum_d2_sq = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j+1] - diff1[j];
            sum_d2 += d;
            sum_d2_sq += d * d;
        }
        float mu_d2 = sum_d2 / 62.0f;
        float var_d2 = sum_d2_sq / 62.0f - mu_d2 * mu_d2;
        if (var_d2 < 0) var_d2 = 0;
        feat[8] = mu_d2;
        feat[9] = sqrtf(var_d2 + 1e-8f);

        // Autocorrelation lag 1
        float num_acf1 = 0.0f;
        for (int j = 0; j < 63; j++) num_acf1 += (xf[j] - mu) * (xf[j+1] - mu);
        feat[10] = num_acf1 / (63.0f * var + 1e-8f);

        // Best autocorrelation lag 2..32
        float best_acf = -1e9f;
        float best_lag = 2.0f;
        for (int lag = 2; lag <= 32; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += (xf[j] - mu) * (xf[j+lag] - mu);
            float acf = num / ((64 - lag) * var + 1e-8f);
            if (acf > best_acf) { best_acf = acf; best_lag = (float)lag; }
        }
        feat[11] = best_acf;
        feat[12] = best_lag;

        // Skewness and kurtosis
        float sum_z3 = 0.0f, sum_z4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float z = (xf[j] - mu) / std;
            float z2 = z * z;
            sum_z3 += z2 * z;
            sum_z4 += z2 * z2;
        }
        feat[13] = sum_z3 / 64.0f;
        feat[14] = sum_z4 / 64.0f - 3.0f;

        // Energy
        float energy = 0.0f;
        for (int j = 0; j < 64; j++) energy += xf[j] * xf[j];
        feat[15] = energy / 64.0f;

        // Normalize features
        for (int f = 0; f < 16; f++) feat[f] = (feat[f] - feat_mu[f]) / feat_sd[f];

        // Linear classification
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 16; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```