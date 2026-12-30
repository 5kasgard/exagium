```hypothesis
Family: feat-anom (hand-crafted time-series features + logistic regression).
Why: The data are 64-sample quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. A small set of interpretable features (moments, differences, autocorrelations, half-window contrasts, spike fractions) captures all three anomaly types with minimal compute. A linear classifier on these features should match or exceed the 0.9880 SOTA at a fraction of the cost of CNNs.
Failure signal: Dev accuracy ≤ 0.9795 (featlog baseline) or instruction count > 20k/item.
```
```python
"""feat-anom: hand-crafted features for 64-sample anomaly windows + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic=0x46454131 ('FEA1')
  uint32 n_feat (24)
  uint32 n_class (2)
  float32 feat_mean[24]
  float32 feat_std[24]
  float32 W[2][24]
  float32 b[2]
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 24
MAGIC = 0x46454131

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32) - 128.0  # center at 0
    for i in range(n):
        xi = x[i]
        # 0: mean
        mu = xi.mean()
        f[i, 0] = mu
        # 1: std
        sd = xi.std()
        f[i, 1] = sd
        # 2: min
        f[i, 2] = xi.min()
        # 3: max
        f[i, 3] = xi.max()
        # first differences
        d1 = np.diff(xi)
        ad1 = np.abs(d1)
        # 4: mean abs diff1
        f[i, 4] = ad1.mean()
        # 5: std diff1
        f[i, 5] = d1.std()
        # 6: max abs diff1
        f[i, 6] = ad1.max()
        # second differences
        d2 = np.diff(d1)
        ad2 = np.abs(d2)
        # 7: mean abs diff2
        f[i, 7] = ad2.mean()
        # 8: std diff2
        f[i, 8] = d2.std()
        # 9: max abs diff2
        f[i, 9] = ad2.max()
        # autocorrelations at lags 1,2,4,8,16,32
        xc = xi - mu
        var = (xc * xc).mean()
        if var > 0:
            for li, lag in enumerate([1, 2, 4, 8, 16, 32]):
                f[i, 10 + li] = (xc[:-lag] * xc[lag:]).mean() / var
        else:
            f[i, 10:16] = 0.0
        # 16: zero crossing rate (on centered)
        f[i, 16] = ((xc[:-1] * xc[1:]) < 0).mean()
        # 17: fraction > mu + 2*sd
        f[i, 17] = (xi > mu + 2 * sd).mean() if sd > 0 else 0.0
        # 18: fraction < mu - 2*sd
        f[i, 18] = (xi < mu - 2 * sd).mean() if sd > 0 else 0.0
        # 19: level shift (first half mean - second half mean)
        half = 32
        f[i, 19] = xi[:half].mean() - xi[half:].mean()
        # 20: variance shift (first half std - second half std)
        f[i, 20] = xi[:half].std() - xi[half:].std()
        # 21: energy (mean square)
        f[i, 21] = (xi * xi).mean()
        # 22: peak-to-peak
        f[i, 22] = xi.max() - xi.min()
        # 23: median absolute deviation (approx)
        f[i, 23] = np.median(np.abs(xi - mu))
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64

    F = extract_features(X)
    n, d = F.shape
    assert d == N_FEAT

    # standardize features on training set
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<3I", MAGIC, N_FEAT, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* feat-anom infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   uint32 magic=0x46454131, uint32 n_feat=24, uint32 n_class=2
 *   float32 feat_mean[24], feat_std[24]
 *   float32 W[2][24], bias[2]
 */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 12 || hd[0] != 0x46454131 || hd[1] != 24 || hd[2] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    const float *fmean = (const float *)(hd + 3);
    const float *fstd  = fmean + 24;
    const float *W     = fstd + 24;   // [2][24]
    const float *bias  = W + 48;      // [2]
    size_t expected = 12 + 24*4 + 24*4 + 48*4 + 2*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[24], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to centered float
        float xc[64];
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j] - 128.0f;
            xc[j] = v;
            sum += v;
        }
        float mu = sum / 64.0f;

        // variance
        float var = 0.0f;
        float xmin = xc[0], xmax = xc[0];
        for (int j = 0; j < 64; j++) {
            float d = xc[j] - mu;
            var += d * d;
            if (xc[j] < xmin) xmin = xc[j];
            if (xc[j] > xmax) xmax = xc[j];
        }
        var /= 64.0f;
        float sd = sqrtf(var);

        // first differences
        float d1[63], ad1_sum = 0.0f, ad1_max = 0.0f, d1_sq = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xc[j+1] - xc[j];
            d1[j] = d;
            float ad = fabsf(d);
            ad1_sum += ad;
            if (ad > ad1_max) ad1_max = ad;
            d1_sq += d * d;
        }
        float mean_ad1 = ad1_sum / 63.0f;
        float std_d1 = sqrtf(d1_sq / 63.0f - mean_ad1 * mean_ad1); // approx, but ok

        // second differences
        float d2[62], ad2_sum = 0.0f, ad2_max = 0.0f, d2_sq = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = d1[j+1] - d1[j];
            d2[j] = d;
            float ad = fabsf(d);
            ad2_sum += ad;
            if (ad > ad2_max) ad2_max = ad;
            d2_sq += d * d;
        }
        float mean_ad2 = ad2_sum / 62.0f;
        float std_d2 = sqrtf(d2_sq / 62.0f - mean_ad2 * mean_ad2);

        // autocorrelations at lags 1,2,4,8,16,32
        float ac[6] = {0};
        if (var > 1e-6f) {
            int lags[6] = {1, 2, 4, 8, 16, 32};
            for (int li = 0; li < 6; li++) {
                int lag = lags[li];
                float corr = 0.0f;
                for (int j = 0; j < 64 - lag; j++) corr += (xc[j] - mu) * (xc[j+lag] - mu);
                ac[li] = corr / ((64 - lag) * var);
            }
        }

        // zero crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if ((xc[j] - mu) * (xc[j+1] - mu) < 0) zc++;
        float zcr = zc / 63.0f;

        // spike fractions
        float hi_thresh = mu + 2.0f * sd;
        float lo_thresh = mu - 2.0f * sd;
        int hi_cnt = 0, lo_cnt = 0;
        for (int j = 0; j < 64; j++) {
            if (xc[j] > hi_thresh) hi_cnt++;
            if (xc[j] < lo_thresh) lo_cnt++;
        }
        float frac_hi = hi_cnt / 64.0f;
        float frac_lo = lo_cnt / 64.0f;

        // half-window stats
        float sum1 = 0.0f, sum2 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
        for (int j = 0; j < 32; j++) { sum1 += xc[j]; sq1 += xc[j]*xc[j]; }
        for (int j = 32; j < 64; j++) { sum2 += xc[j]; sq2 += xc[j]*xc[j]; }
        float mu1 = sum1 / 32.0f, mu2 = sum2 / 32.0f;
        float var1 = sq1 / 32.0f - mu1*mu1;
        float var2 = sq2 / 32.0f - mu2*mu2;
        float sd1 = sqrtf(var1 > 0 ? var1 : 0);
        float sd2 = sqrtf(var2 > 0 ? var2 : 0);
        float level_shift = mu1 - mu2;
        float var_shift = sd1 - sd2;

        // energy
        float energy = (sq1 + sq2) / 64.0f;

        // peak-to-peak
        float ptp = xmax - xmin;

        // median absolute deviation (approximate via quickselect on abs devs)
        float absdev[64];
        for (int j = 0; j < 64; j++) absdev[j] = fabsf(xc[j] - mu);
        // simple nth_element for median (64 is small)
        for (int j = 0; j < 32; j++) {
            int min_idx = j;
            for (int k = j+1; k < 64; k++) if (absdev[k] < absdev[min_idx]) min_idx = k;
            float tmp = absdev[j]; absdev[j] = absdev[min_idx]; absdev[min_idx] = tmp;
        }
        float mad = (absdev[31] + absdev[32]) * 0.5f;

        // assemble feature vector
        feat[0] = mu;
        feat[1] = sd;
        feat[2] = xmin;
        feat[3] = xmax;
        feat[4] = mean_ad1;
        feat[5] = std_d1;
        feat[6] = ad1_max;
        feat[7] = mean_ad2;
        feat[8] = std_d2;
        feat[9] = ad2_max;
        for (int li = 0; li < 6; li++) feat[10 + li] = ac[li];
        feat[16] = zcr;
        feat[17] = frac_hi;
        feat[18] = frac_lo;
        feat[19] = level_shift;
        feat[20] = var_shift;
        feat[21] = energy;
        feat[22] = ptp;
        feat[23] = mad;

        // standardize
        for (int j = 0; j < 24; j++) {
            feat[j] = (feat[j] - fmean[j]) / fstd[j];
        }

        // linear classifier
        scores[0] = bias[0];
        scores[1] = bias[1];
        for (int c = 0; c < 2; c++) {
            const float *wc = W + c * 24;
            for (int j = 0; j < 24; j++) scores[c] += feat[j] * wc[j];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```