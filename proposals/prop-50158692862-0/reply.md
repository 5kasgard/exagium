```hypothesis
Family: label-feat-linear (handcrafted features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) in 64-sample quantized sinusoids are poorly captured by per-sample linear weights. A small set of statistical and spectral features (mean, std, min, max, diff energies, autocorrelations, zero-crossings, outlier fraction) condenses each window into ~15 informative numbers. A linear model on these features should exceed raw linear accuracy while reducing inference cost (64→15 inputs).
Failure signal: dev accuracy ≤ label-linear baseline, or instruction count per item not substantially lower.
```

```python
"""label-feat-linear: handcrafted features + logistic regression for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464C4631, F, C; float32 mean[F], std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 15  # number of handcrafted features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> float64
    n = X.shape[0]
    feats = np.zeros((n, F), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: min
    feats[:, 2] = x.min(axis=1)
    # 3: max
    feats[:, 3] = x.max(axis=1)
    # 4: range
    feats[:, 4] = feats[:, 3] - feats[:, 2]
    # 5: median (approximate via percentile)
    feats[:, 5] = np.percentile(x, 50, axis=1)
    # 6: skew (Fisher-Pearson)
    m3 = ((x - feats[:, 0:1]) ** 3).mean(axis=1)
    feats[:, 6] = m3 / (feats[:, 1] ** 3 + 1e-12)
    # 7: kurtosis (excess)
    m4 = ((x - feats[:, 0:1]) ** 4).mean(axis=1)
    feats[:, 7] = m4 / (feats[:, 1] ** 4 + 1e-12) - 3.0
    # 8: first difference energy
    diff1 = np.diff(x, axis=1)
    feats[:, 8] = (diff1 ** 2).sum(axis=1)
    # 9: second difference energy
    diff2 = np.diff(diff1, axis=1)
    feats[:, 9] = (diff2 ** 2).sum(axis=1)
    # 10: autocorr lag 1
    xm = x - feats[:, 0:1]
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm ** 2).sum(axis=1) + 1e-12
    feats[:, 10] = num / den
    # 11: autocorr lag 2
    if x.shape[1] > 2:
        num2 = (xm[:, :-2] * xm[:, 2:]).sum(axis=1)
        feats[:, 11] = num2 / den
    # 12: zero crossings of diff1 (sign changes)
    sgn = np.sign(diff1)
    zc = (sgn[:, :-1] * sgn[:, 1:] < 0).sum(axis=1)
    feats[:, 12] = zc
    # 13: max absolute first difference (spike)
    feats[:, 13] = np.abs(diff1).max(axis=1)
    # 14: fraction of samples > mean + 2*std (outlier fraction)
    thresh = feats[:, 0:1] + 2 * feats[:, 1:2]
    feats[:, 14] = (x > thresh).mean(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    Z = extract_features(X_raw)  # (n, F) float64
    n, f = Z.shape
    assert f == F

    # Normalize features
    rng = np.random.default_rng(SEED)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # Logistic regression (Adam)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx].astype(np.float32), y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, F, C; mean[F], std[F], W[F*C], b[C] (all float32 little-endian)
    out = struct.pack("<3i", 0x464C4631, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x464C4631), F, C; float32 mean[F], std[F], W[F*C], b[C]. */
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

/* Compute the 15 features from 64 uint8 samples into float dst[15]. */
static void compute_features(const unsigned char *x, float *dst) {
    double sum = 0.0, sum2 = 0.0;
    double minv = 255.0, maxv = 0.0;
    for (int i = 0; i < 64; i++) {
        double v = x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    double mean = sum / 64.0;
    double variance = sum2 / 64.0 - mean * mean;
    double std = sqrt(variance > 0.0 ? variance : 1.0);
    double range = maxv - minv;

    /* median: sort copy */
    double sorted[64];
    for (int i = 0; i < 64; i++) sorted[i] = x[i];
    for (int i = 0; i < 63; i++)
        for (int j = i + 1; j < 64; j++)
            if (sorted[j] < sorted[i]) { double t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    double median = (sorted[31] + sorted[32]) * 0.5;

    /* skew and kurtosis */
    double m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = x[i] - mean;
        double d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m3 /= 64.0; m4 /= 64.0;
    double skew = (std > 0) ? m3 / (std * std * std) : 0.0;
    double kurt = (std > 0) ? m4 / (std * std * std * std) - 3.0 : 0.0;

    /* first and second differences */
    double diff1[63], diff2[62];
    double diff1_energy = 0.0, diff2_energy = 0.0;
    double max_abs_diff1 = 0.0;
    for (int i = 0; i < 63; i++) {
        diff1[i] = x[i + 1] - x[i];
        double ad = fabs(diff1[i]);
        diff1_energy += ad * ad;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    for (int i = 0; i < 62; i++) {
        diff2[i] = diff1[i + 1] - diff1[i];
        diff2_energy += diff2[i] * diff2[i];
    }

    /* autocorr lag 1 and 2 */
    double ac1_num = 0.0, ac2_num = 0.0, ac_den = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = x[i] - mean;
        ac_den += d * d;
    }
    for (int i = 0; i < 63; i++) ac1_num += (x[i] - mean) * (x[i + 1] - mean);
    for (int i = 0; i < 62; i++) ac2_num += (x[i] - mean) * (x[i + 2] - mean);
    double ac1 = (ac_den > 0) ? ac1_num / ac_den : 0.0;
    double ac2 = (ac_den > 0) ? ac2_num / ac_den : 0.0;

    /* zero crossings of diff1 */
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        double a = diff1[i], b = diff1[i + 1];
        if ((a > 0 && b < 0) || (a < 0 && b > 0)) zc++;
    }

    /* outlier fraction: > mean + 2*std */
    double thresh = mean + 2.0 * std;
    int outliers = 0;
    for (int i = 0; i < 64; i++) if (x[i] > thresh) outliers++;
    double outlier_frac = outliers / 64.0;

    dst[0] = (float)mean;
    dst[1] = (float)std;
    dst[2] = (float)minv;
    dst[3] = (float)maxv;
    dst[4] = (float)range;
    dst[5] = (float)median;
    dst[6] = (float)skew;
    dst[7] = (float)kurt;
    dst[8] = (float)diff1_energy;
    dst[9] = (float)diff2_energy;
    dst[10] = (float)ac1;
    dst[11] = (float)ac2;
    dst[12] = (float)zc;
    dst[13] = (float)max_abs_diff1;
    dst[14] = (float)outlier_frac;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x464C4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 15 || C != 2) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *b    = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[15], normed[15], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) normed[j] = (feats[j] - mean[j]) / std[j];
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < F; j++) {
            float w0 = W[j * C + 0];
            float w1 = W[j * C + 1];
            logits[0] += normed[j] * w0;
            logits[1] += normed[j] * w1;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```