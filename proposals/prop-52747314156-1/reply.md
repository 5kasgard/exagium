```hypothesis
Family: label-temporal (statistical/temporal features + logistic regression).
Why: The anomaly types (spikes, level shifts, frequency changes) in 64-sample quantized sinusoids
manifest clearly in temporal statistics (differences, autocorrelation, peak/valley counts) and
distribution moments. A 32-dimensional handcrafted feature vector captures these with far fewer
parameters (32*2=64 weights) than label-linear's 16K, enabling faster inference and better
generalization on the 10% anomaly rate. The features are computable in C with double precision
matching Python exactly.
Failure signal: Dev accuracy <= label-linear (no accuracy gain) or instructions/item >= 2x label-linear.
```

```python
"""label-temporal: temporal/statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Features (32): moments, differences, zero-crossings, autocorrelations, peak/valley stats.
Exports: magic(0x54454D50), n_feat(32), n_class(2), feat_mean[32], feat_std[32], W[32,2], b[2] all float32."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT, MAGIC = 32, 0x54454D50  # "TEMP"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(b):
    """bytes (0..255) -> float64 approx x where byte = round(clip((x+4)/8*255, 0, 255))"""
    return (b.astype(np.float64) / 255.0) * 8.0 - 4.0


def extract_features(x):
    """x: float64[64] -> float64[32]"""
    f = np.empty(N_FEAT, dtype=np.float64)
    dx = np.diff(x)
    d2x = np.diff(dx)
    n = len(x)

    # 0-1: mean, std of x
    f[0] = x.mean()
    f[1] = x.std() if n > 1 else 0.0

    # 2-5: mean, std, max, min of first diff
    f[2] = dx.mean()
    f[3] = dx.std() if len(dx) > 1 else 0.0
    f[4] = dx.max()
    f[5] = dx.min()

    # 6-9: mean, std, max, min of second diff
    f[6] = d2x.mean()
    f[7] = d2x.std() if len(d2x) > 1 else 0.0
    f[8] = d2x.max()
    f[9] = d2x.min()

    # 10: zero-crossing rate of x
    f[10] = ((x[:-1] * x[1:]) < 0).mean() if n > 1 else 0.0
    # 11: zero-crossing rate of dx
    f[11] = ((dx[:-1] * dx[1:]) < 0).mean() if len(dx) > 1 else 0.0

    # 12: energy
    f[12] = np.sum(x * x)

    # 13-15: max, min, range
    f[13] = x.max()
    f[14] = x.min()
    f[15] = f[13] - f[14]

    # 16: skewness
    m3 = np.mean((x - f[0]) ** 3)
    f[16] = m3 / (f[1] ** 3 + 1e-12)

    # 17: kurtosis (excess)
    m4 = np.mean((x - f[0]) ** 4)
    f[17] = m4 / (f[1] ** 4 + 1e-12) - 3.0

    # 18: mean absolute deviation
    f[18] = np.mean(np.abs(x - f[0]))

    # 19-20: fraction beyond +/- 2 std
    if f[1] > 0:
        f[19] = np.mean(x > f[0] + 2 * f[1])
        f[20] = np.mean(x < f[0] - 2 * f[1])
    else:
        f[19] = f[20] = 0.0

    # 21-24: autocorrelation at lags 1,2,4,8
    xc = x - f[0]
    denom = np.sum(xc * xc) + 1e-12
    for idx, lag in enumerate([1, 2, 4, 8]):
        if lag < n:
            f[21 + idx] = np.sum(xc[:-lag] * xc[lag:]) / denom
        else:
            f[21 + idx] = 0.0

    # 25-26: peak/valley counts (local maxima/minima)
    peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
    valleys = ((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])).sum()
    f[25] = float(peaks)
    f[26] = float(valleys)

    # 27-28: mean peak height / valley depth (relative to mean)
    if peaks > 0:
        peak_mask = (x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])
        f[27] = np.mean(x[1:-1][peak_mask] - f[0])
    else:
        f[27] = 0.0
    if valleys > 0:
        valley_mask = (x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])
        f[28] = np.mean(f[0] - x[1:-1][valley_mask])
    else:
        f[28] = 0.0

    # 29-30: std of peak heights / valley depths
    if peaks > 1:
        peak_mask = (x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])
        f[29] = np.std(x[1:-1][peak_mask])
    else:
        f[29] = 0.0
    if valleys > 1:
        valley_mask = (x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])
        f[30] = np.std(x[1:-1][valley_mask])
    else:
        f[30] = 0.0

    # 31: peak-to-average ratio (crest factor)
    f[31] = (np.max(np.abs(x)) / (f[1] + 1e-12)) if f[1] > 0 else 0.0

    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Extract features
    print("Extracting features...", file=sys.stderr)
    X_feat = np.empty((n, N_FEAT), dtype=np.float64)
    for i in range(n):
        X_feat[i] = extract_features(dequantize(X_bytes[i]))

    # Normalize features (z-score)
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((X_feat - feat_mean) / feat_std).astype(np.float32)

    # Logistic regression with Adam (same as label-linear)
    rng = np.random.default_rng(SEED)
    k = N_FEAT
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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

    # Pack weights: magic, n_feat, n_class, feat_mean[32], feat_std[32], W[32,2], b[2] (all float32 LE)
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype(np.float32).tobytes()
    out += feat_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()

    open(sys.argv[4], "wb").write(out)
    print(f"Wrote {len(out)} bytes to {sys.argv[4]}", file=sys.stderr)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x54454D50), n_feat(32), n_class(2),
 *   feat_mean[32], feat_std[32] (float32), W[32][2] (float32), b[2] (float32). */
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

/* Extract 32 features from 64 bytes (uint8) -> double[32] */
static void extract_features(const unsigned char *bytes, double *feat) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0) * 8.0 - 4.0;

    double dx[63], d2x[62];
    for (int i = 0; i < 63; i++) dx[i] = x[i+1] - x[i];
    for (int i = 0; i < 62; i++) d2x[i] = dx[i+1] - dx[i];

    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < 64; i++) { sum += x[i]; sum2 += x[i]*x[i]; }
    double mean = sum / 64.0;
    double var = sum2/64.0 - mean*mean;
    double std = var > 0 ? sqrt(var) : 0.0;

    feat[0] = mean;                 // 0: mean
    feat[1] = std;                  // 1: std

    // dx stats
    double dx_sum = 0.0, dx_sum2 = 0.0, dx_max = dx[0], dx_min = dx[0];
    for (int i = 0; i < 63; i++) { dx_sum += dx[i]; dx_sum2 += dx[i]*dx[i];
        if (dx[i] > dx_max) dx_max = dx[i]; if (dx[i] < dx_min) dx_min = dx[i]; }
    feat[2] = dx_sum / 63.0;        // 2: mean(dx)
    double dx_var = dx_sum2/63.0 - feat[2]*feat[2];
    feat[3] = dx_var > 0 ? sqrt(dx_var) : 0.0; // 3: std(dx)
    feat[4] = dx_max;               // 4: max(dx)
    feat[5] = dx_min;               // 5: min(dx)

    // d2x stats
    double d2x_sum = 0.0, d2x_sum2 = 0.0, d2x_max = d2x[0], d2x_min = d2x[0];
    for (int i = 0; i < 62; i++) { d2x_sum += d2x[i]; d2x_sum2 += d2x[i]*d2x[i];
        if (d2x[i] > d2x_max) d2x_max = d2x[i]; if (d2x[i] < d2x_min) d2x_min = d2x[i]; }
    feat[6] = d2x_sum / 62.0;       // 6: mean(d2x)
    double d2x_var = d2x_sum2/62.0 - feat[6]*feat[6];
    feat[7] = d2x_var > 0 ? sqrt(d2x_var) : 0.0; // 7: std(d2x)
    feat[8] = d2x_max;              // 8: max(d2x)
    feat[9] = d2x_min;              // 9: min(d2x)

    // zero-crossing rates
    int zcr_x = 0, zcr_dx = 0;
    for (int i = 0; i < 63; i++) if (x[i] * x[i+1] < 0) zcr_x++;
    for (int i = 0; i < 62; i++) if (dx[i] * dx[i+1] < 0) zcr_dx++;
    feat[10] = zcr_x / 63.0;        // 10: zcr(x)
    feat[11] = zcr_dx / 62.0;       // 11: zcr(dx)

    // energy
    feat[12] = sum2;                // 12: energy

    // max, min, range
    double x_max = x[0], x_min = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] > x_max) x_max = x[i]; if (x[i] < x_min) x_min = x[i]; }
    feat[13] = x_max;               // 13: max
    feat[14] = x_min;               // 14: min
    feat[15] = x_max - x_min;       // 15: range

    // skewness, kurtosis
    double m3 = 0.0, m4 = 0.0, mad = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = x[i] - mean;
        double d2 = d*d;
        m3 += d2*d;
        m4 += d2*d2;
        mad += fabs(d);
    }
    m3 /= 64.0; m4 /= 64.0; mad /= 64.0;
    double std3 = std*std*std + 1e-12, std4 = std3*std + 1e-12;
    feat[16] = m3 / std3;           // 16: skewness
    feat[17] = m4 / std4 - 3.0;     // 17: excess kurtosis
    feat[18] = mad;                 // 18: mean absolute deviation

    // fraction beyond +/- 2 std
    int cnt_hi = 0, cnt_lo = 0;
    if (std > 0) {
        double hi_th = mean + 2*std, lo_th = mean - 2*std;
        for (int i = 0; i < 64; i++) {
            if (x[i] > hi_th) cnt_hi++;
            if (x[i] < lo_th) cnt_lo++;
        }
    }
    feat[19] = cnt_hi / 64.0;       // 19: frac above +2std
    feat[20] = cnt_lo / 64.0;       // 20: frac below -2std

    // autocorrelation at lags 1,2,4,8
    double denom = 0.0;
    for (int i = 0; i < 64; i++) { double d = x[i]-mean; denom += d*d; }
    denom += 1e-12;
    int lags[4] = {1,2,4,8};
    for (int li = 0; li < 4; li++) {
        int lag = lags[li];
        double num = 0.0;
        for (int i = 0; i < 64-lag; i++) num += (x[i]-mean)*(x[i+lag]-mean);
        feat[21+li] = num / denom;  // 21-24: autocorr lag 1,2,4,8
    }

    // peaks and valleys
    int peaks = 0, valleys = 0;
    double peak_sum = 0.0, valley_sum = 0.0, peak_sum2 = 0.0, valley_sum2 = 0.0;
    for (int i = 1; i < 63; i++) {
        if (x[i] > x[i-1] && x[i] > x[i+1]) {
            peaks++; peak_sum += x[i] - mean; peak_sum2 += (x[i] - mean)*(x[i] - mean);
        }
        if (x[i] < x[i-1] && x[i] < x[i+1]) {
            valleys++; valley_sum += mean - x[i]; valley_sum2 += (mean - x[i])*(mean - x[i]);
        }
    }
    feat[25] = (double)peaks;       // 25: peak count
    feat[26] = (double)valleys;     // 26: valley count
    feat[27] = peaks ? peak_sum / peaks : 0.0;           // 27: mean peak height
    feat[28] = valleys ? valley_sum / valleys : 0.0;     // 28: mean valley depth
    feat[29] = peaks > 1 ? sqrt(peak_sum2/peaks - feat[27]*feat[27]) : 0.0; // 29: std peak height
    feat[30] = valleys > 1 ? sqrt(valley_sum2/valleys - feat[28]*feat[28]) : 0.0; // 30: std valley depth

    // crest factor (peak-to-RMS)
    double max_abs = 0.0;
    for (int i = 0; i < 64; i++) { double a = fabs(x[i]); if (a > max_abs) max_abs = a; }
    feat[31] = max_abs / (std + 1e-12); // 31: crest factor
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[32];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        extract_features(xi, feat);

        // normalize and compute logits
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < n_feat; j++) {
            float z = (float)((feat[j] - feat_mean[j]) / feat_std[j]);
            logits[0] += z * W[j * C + 0];
            logits[1] += z * W[j * C + 1];
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```