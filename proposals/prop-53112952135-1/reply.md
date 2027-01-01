```hypothesis
Family: label-temporal (32 hand-crafted temporal features + logistic regression).
Why: Anomalies in quantized sinusoids (spikes, level shifts, frequency changes) manifest in derivatives, autocorrelation, and local statistics. A small fixed feature set captures these patterns better than per-byte linear weights, with far fewer parameters (32 vs 64*256) and faster inference.
Failure: Dev accuracy ≤ label-linear, or inference instructions/item > 2× label-linear.
```
```python
"""label-temporal: 32 hand-crafted temporal features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (32): mean, std, min, max, range,
               mean/abs-mean/std/max of 1st diff,
               mean/abs-mean/std/max of 2nd diff,
               autocorr lags 1-4,
               zero-crossing rate (centered),
               energy ratio (first/second half),
               peak count, skewness, kurtosis,
               quantiles (0.05, 0.25, 0.5, 0.75, 0.95).
Exported: magic 0x54454D50, n_feat(32), n_class(2),
          float32 feat_mean[32], feat_std[32], weight[32][2], bias[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 32
N_CLASS = 2
MAGIC = 0x54454D50  # "TEMP"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (n, 64) uint8 -> float64
    n = x.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    xf = x.astype(np.float64)
    # 0-4: basic stats
    f[:, 0] = xf.mean(axis=1)
    f[:, 1] = xf.std(axis=1)
    f[:, 2] = xf.min(axis=1)
    f[:, 3] = xf.max(axis=1)
    f[:, 4] = f[:, 3] - f[:, 2]
    # first differences (63)
    d1 = np.diff(xf, axis=1)
    f[:, 5] = d1.mean(axis=1)
    f[:, 6] = np.abs(d1).mean(axis=1)
    f[:, 7] = d1.std(axis=1)
    f[:, 8] = np.abs(d1).max(axis=1)
    # second differences (62)
    d2 = np.diff(d1, axis=1)
    f[:, 9] = d2.mean(axis=1)
    f[:, 10] = np.abs(d2).mean(axis=1)
    f[:, 11] = d2.std(axis=1)
    f[:, 12] = np.abs(d2).max(axis=1)
    # autocorr lags 1-4
    xc = xf - xf.mean(axis=1, keepdims=True)
    var = (xc * xc).mean(axis=1) + 1e-12
    for lag in range(1, 5):
        f[:, 12 + lag] = (xc[:, :-lag] * xc[:, lag:]).mean(axis=1) / var
    # zero-crossing rate on centered signal
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1) / 63.0
    f[:, 17] = zc
    # energy ratio first/second half
    e1 = (xc[:, :32] ** 2).sum(axis=1)
    e2 = (xc[:, 32:] ** 2).sum(axis=1)
    f[:, 18] = e1 / (e2 + 1e-12)
    # peak count (local maxima in centered signal)
    peaks = ((xc[:, 1:-1] > xc[:, :-2]) & (xc[:, 1:-1] > xc[:, 2:])).sum(axis=1)
    f[:, 19] = peaks
    # skewness, kurtosis
    std = xf.std(axis=1) + 1e-12
    z = (xf - xf.mean(axis=1, keepdims=True)) / std[:, None]
    f[:, 20] = (z ** 3).mean(axis=1)
    f[:, 21] = (z ** 4).mean(axis=1) - 3.0
    # quantiles
    qs = np.percentile(xf, [5, 25, 50, 75, 95], axis=1).T
    f[:, 22:27] = qs
    # additional: median abs diff, mad, iqr
    f[:, 27] = np.median(np.abs(d1), axis=1)
    f[:, 28] = np.median(np.abs(xf - np.median(xf, axis=1, keepdims=True)), axis=1)
    f[:, 29] = qs[:, 3] - qs[:, 1]  # IQR
    # spectral flatness approx: geometric mean / arithmetic mean of periodogram (4 bins)
    # Use FFT on first 32 samples for speed
    from numpy.fft import rfft
    spec = np.abs(rfft(xf[:, :32], n=32, axis=1)) ** 2
    spec += 1e-12
    gm = np.exp(np.log(spec).mean(axis=1))
    am = spec.mean(axis=1)
    f[:, 30] = gm / am
    # last feature: max autocorr (lag 1-4) - captures periodicity strength
    f[:, 31] = f[:, 13:17].max(axis=1)
    return f.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]
    # extract features
    X = extract_features(X_raw)
    # standardize on train
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X - feat_mean) / feat_std
    # logistic regression (Adam)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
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
    # pack weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x54454D50), n_feat(32), n_class(2),
 *   feat_mean[32], feat_std[32], weight[32][2], bias[2] (all float32 LE). */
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

static void compute_features(const unsigned char *x, const float *fmean, const float *fstd, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    // basic stats
    float sum = 0, sum2 = 0, xmin = 255, xmax = 0;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v; sum2 += v * v;
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = sqrtf(var > 0 ? var : 1e-12f);
    feat[0] = (mean - fmean[0]) / fstd[0];
    feat[1] = (std - fmean[1]) / fstd[1];
    feat[2] = (xmin - fmean[2]) / fstd[2];
    feat[3] = (xmax - fmean[3]) / fstd[3];
    feat[4] = ((xmax - xmin) - fmean[4]) / fstd[4];
    // first differences
    float d1[63], ad1_sum = 0, d1_sum = 0, d1_sum2 = 0, ad1_max = 0;
    for (int i = 0; i < 63; i++) {
        float d = xf[i+1] - xf[i];
        d1[i] = d;
        d1_sum += d;
        ad1_sum += fabsf(d);
        d1_sum2 += d * d;
        if (fabsf(d) > ad1_max) ad1_max = fabsf(d);
    }
    float d1_mean = d1_sum / 63.0f;
    float d1_var = d1_sum2 / 63.0f - d1_mean * d1_mean;
    float d1_std = sqrtf(d1_var > 0 ? d1_var : 1e-12f);
    feat[5] = (d1_mean - fmean[5]) / fstd[5];
    feat[6] = ((ad1_sum / 63.0f) - fmean[6]) / fstd[6];
    feat[7] = (d1_std - fmean[7]) / fstd[7];
    feat[8] = (ad1_max - fmean[8]) / fstd[8];
    // second differences
    float d2[62], d2_sum = 0, ad2_sum = 0, d2_sum2 = 0, ad2_max = 0;
    for (int i = 0; i < 62; i++) {
        float d = d1[i+1] - d1[i];
        d2[i] = d;
        d2_sum += d;
        ad2_sum += fabsf(d);
        d2_sum2 += d * d;
        if (fabsf(d) > ad2_max) ad2_max = fabsf(d);
    }
    float d2_mean = d2_sum / 62.0f;
    float d2_var = d2_sum2 / 62.0f - d2_mean * d2_mean;
    float d2_std = sqrtf(d2_var > 0 ? d2_var : 1e-12f);
    feat[9] = (d2_mean - fmean[9]) / fstd[9];
    feat[10] = ((ad2_sum / 62.0f) - fmean[10]) / fstd[10];
    feat[11] = (d2_std - fmean[11]) / fstd[11];
    feat[12] = (ad2_max - fmean[12]) / fstd[12];
    // autocorr lags 1-4 on centered signal
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float xc_var = 0;
    for (int i = 0; i < 64; i++) xc_var += xc[i] * xc[i];
    xc_var /= 64.0f;
    if (xc_var < 1e-12f) xc_var = 1e-12f;
    for (int lag = 1; lag <= 4; lag++) {
        float ac = 0;
        for (int i = 0; i < 64 - lag; i++) ac += xc[i] * xc[i + lag];
        ac /= (64 - lag);
        feat[12 + lag] = ((ac / xc_var) - fmean[12 + lag]) / fstd[12 + lag];
    }
    // zero-crossing rate
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0) zc++;
    feat[17] = (((float)zc / 63.0f) - fmean[17]) / fstd[17];
    // energy ratio first/second half
    float e1 = 0, e2 = 0;
    for (int i = 0; i < 32; i++) e1 += xc[i] * xc[i];
    for (int i = 32; i < 64; i++) e2 += xc[i] * xc[i];
    float er = e1 / (e2 + 1e-12f);
    feat[18] = (er - fmean[18]) / fstd[18];
    // peak count
    int peaks = 0;
    for (int i = 1; i < 63; i++) if (xc[i] > xc[i-1] && xc[i] > xc[i+1]) peaks++;
    feat[19] = (((float)peaks) - fmean[19]) / fstd[19];
    // skewness, kurtosis
    float skew = 0, kurt = 0;
    for (int i = 0; i < 64; i++) {
        float z = xc[i] / std;
        skew += z * z * z;
        kurt += z * z * z * z;
    }
    skew /= 64.0f;
    kurt = kurt / 64.0f - 3.0f;
    feat[20] = (skew - fmean[20]) / fstd[20];
    feat[21] = (kurt - fmean[21]) / fstd[21];
    // quantiles (approximate via sorting 64 values - use selection for 5,25,50,75,95)
    // Simple approach: copy and sort (64 is tiny)
    float sorted[64];
    memcpy(sorted, xf, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    float qs[5];
    qs[0] = sorted[3];   // 5% ~ 3.2 -> index 3
    qs[1] = sorted[15];  // 25% -> index 15
    qs[2] = sorted[31];  // 50% -> index 31
    qs[3] = sorted[47];  // 75% -> index 47
    qs[4] = sorted[60];  // 95% ~ 60.8 -> index 60
    for (int i = 0; i < 5; i++) feat[22 + i] = (qs[i] - fmean[22 + i]) / fstd[22 + i];
    // median abs diff (of first diff)
    float mad1[63];
    for (int i = 0; i < 63; i++) mad1[i] = fabsf(d1[i]);
    for (int i = 1; i < 63; i++) {
        float key = mad1[i];
        int j = i - 1;
        while (j >= 0 && mad1[j] > key) { mad1[j+1] = mad1[j]; j--; }
        mad1[j+1] = key;
    }
    feat[27] = (mad1[31] - fmean[27]) / fstd[27];
    // median abs dev from median
    float xmed = sorted[31];
    float madx[64];
    for (int i = 0; i < 64; i++) madx[i] = fabsf(xf[i] - xmed);
    for (int i = 1; i < 64; i++) {
        float key = madx[i];
        int j = i - 1;
        while (j >= 0 && madx[j] > key) { madx[j+1] = madx[j]; j--; }
        madx[j+1] = key;
    }
    feat[28] = (madx[31] - fmean[28]) / fstd[28];
    // IQR
    feat[29] = ((qs[3] - qs[1]) - fmean[29]) / fstd[29];
    // spectral flatness approx (4-bin periodogram on first 32 samples)
    // Simple DFT at 4 frequencies
    float spec[4] = {0};
    for (int k = 0; k < 4; k++) {
        float re = 0, im = 0;
        for (int n = 0; n < 32; n++) {
            float angle = 2 * M_PI * k * n / 32.0f;
            re += xf[n] * cosf(angle);
            im -= xf[n] * sinf(angle);
        }
        spec[k] = re * re + im * im + 1e-12f;
    }
    float log_sum = 0, lin_sum = 0;
    for (int k = 0; k < 4; k++) {
        log_sum += logf(spec[k]);
        lin_sum += spec[k];
    }
    float gm = expf(log_sum / 4.0f);
    float am = lin_sum / 4.0f;
    feat[30] = ((gm / am) - fmean[30]) / fstd[30];
    // max autocorr
    float max_ac = feat[13];
    for (int i = 14; i <= 16; i++) if (feat[i] > max_ac) max_ac = feat[i];
    feat[31] = (max_ac - fmean[31]) / fstd[31];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x54454D50 || hdr[1] != 32 || hdr[2] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int n_feat = hdr[1], n_class = hdr[2];
    long expected = 12L + 4L * (2 * n_feat + n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *fmean = (float *)(wb + 12);
    float *fstd = fmean + n_feat;
    float *weight = fstd + n_feat;
    float *bias = weight + n_feat * n_class;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, fmean, fstd, feat);
        for (int c = 0; c < 2; c++) {
            float s = bias[c];
            for (int f = 0; f < 32; f++) s += feat[f] * weight[f * 2 + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```