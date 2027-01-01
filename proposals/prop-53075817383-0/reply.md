```hypothesis
The anomaly windows (spike, level shift, frequency change) create distinct statistical signatures in 64-sample quantized sinusoids. A small set of handcrafted time-series features (mean, variance, differences, autocorrelations, half-window comparisons) captures these signatures better than raw-byte linear models. A logistic regression on 16 such features will exceed 0.988 accuracy at far lower cost than CNNs. If accuracy does not beat 0.988, the feature set is insufficient and we need richer features or a nonlinear layer.
```

```python
"""Time-series feature family for anomaly detection: logistic regression on 16 handcrafted features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x54534646, d=16, H=0, C=2; float32 mean[d], std[d], W[d*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534646  # "TSFF"
D = 16  # number of features
H = 0   # hidden units (0 = linear)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x_bytes):
    """x_bytes: np.array uint8 shape (64,) -> float32 features (16,)"""
    x = x_bytes.astype(np.float32)
    f = np.empty(D, dtype=np.float32)
    # 1 mean
    f[0] = x.mean()
    # 2 std
    f[1] = x.std()
    # 3 max
    f[2] = x.max()
    # 4 min
    f[3] = x.min()
    diff1 = np.diff(x)
    # 5 max abs first diff
    f[4] = np.abs(diff1).max()
    # 6 max abs second diff
    diff2 = np.diff(diff1)
    f[5] = np.abs(diff2).max()
    # 7 mean abs first diff
    f[6] = np.abs(diff1).mean()
    # 8 zero crossings of centered signal
    xc = x - f[0]
    f[7] = np.sum(xc[:-1] * xc[1:] < 0)
    # 9-12 autocorr lag 1..4
    for lag in range(1, 5):
        if lag < len(x):
            c = np.corrcoef(x[:-lag], x[lag:])[0,1]
            f[8 + lag - 1] = c if not np.isnan(c) else 0.0
        else:
            f[8 + lag - 1] = 0.0
    # 13 mean diff first vs second half
    f[12] = x[:32].mean() - x[32:].mean()
    # 14 std diff first vs second half
    f[13] = x[:32].std() - x[32:].std()
    # 15 zero-crossing rate diff first vs second half
    zc_first = np.sum(xc[:31] * xc[1:32] < 0)
    zc_second = np.sum(xc[32:63] * xc[33:64] < 0)
    f[14] = zc_first - zc_second
    # 16 high-frequency energy ratio
    energy_high = np.sum(diff1**2)
    energy_total = np.sum(xc**2)
    f[15] = energy_high / (energy_total + 1e-8)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    n = len(train_recs)
    assert n == len(key_recs)
    C = card["classes"]
    # Build feature matrix
    X = np.zeros((n, D), dtype=np.float32)
    for i, rec in enumerate(train_recs):
        assert len(rec) == card["input"]["bytes"]
        X[i] = extract_features(np.frombuffer(rec, dtype=np.uint8))
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    # Standardize features
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std
    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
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
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Write weights
    out = struct.pack("<4i", MAGIC, D, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Time-series feature family for anomaly detection: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0 or 1).
 * Weights format: magic 0x54534646, d=16, H=0, C=2; float32 mean[d], std[d], W[d*C], b[C]. */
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

static float autocorr(const float *x, int n, int lag) {
    if (lag >= n) return 0.0f;
    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < n - lag; i++) { mean1 += x[i]; mean2 += x[i + lag]; }
    mean1 /= (n - lag); mean2 /= (n - lag);
    float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
    for (int i = 0; i < n - lag; i++) {
        float d1 = x[i] - mean1;
        float d2 = x[i + lag] - mean2;
        num += d1 * d2;
        den1 += d1 * d1;
        den2 += d2 * d2;
    }
    if (den1 == 0.0f || den2 == 0.0f) return 0.0f;
    return num / sqrtf(den1 * den2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54534646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        // compute features
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f; // mean
        float var = 0.0f, maxv = xf[0], minv = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - feat[0];
            var += d * d;
            if (xf[j] > maxv) maxv = xf[j];
            if (xf[j] < minv) minv = xf[j];
        }
        feat[1] = sqrtf(var / 64.0f); // std
        feat[2] = maxv;
        feat[3] = minv;
        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = xf[j+1] - xf[j];
        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
            sum_abs_diff1 += ad;
        }
        feat[4] = max_abs_diff1;
        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        float max_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float ad = fabsf(diff2[j]);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }
        feat[5] = max_abs_diff2;
        feat[6] = sum_abs_diff1 / 63.0f;
        // zero crossings of centered signal
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float d1 = xf[j] - feat[0];
            float d2 = xf[j+1] - feat[0];
            if (d1 * d2 < 0) zc++;
        }
        feat[7] = (float)zc;
        // autocorr lag 1..4
        for (int lag = 1; lag <= 4; lag++) {
            feat[7 + lag] = autocorr(xf, 64, lag);
        }
        // half-window stats
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        feat[12] = sum_first / 32.0f - sum_second / 32.0f;
        float var_first = 0.0f, var_second = 0.0f;
        for (int j = 0; j < 32; j++) {
            float d = xf[j] - sum_first/32.0f;
            var_first += d * d;
        }
        for (int j = 32; j < 64; j++) {
            float d = xf[j] - sum_second/32.0f;
            var_second += d * d;
        }
        feat[13] = sqrtf(var_first/32.0f) - sqrtf(var_second/32.0f);
        // zero-crossing rate diff
        int zc_first = 0, zc_second = 0;
        for (int j = 0; j < 31; j++) {
            float d1 = xf[j] - feat[0];
            float d2 = xf[j+1] - feat[0];
            if (d1 * d2 < 0) zc_first++;
        }
        for (int j = 32; j < 63; j++) {
            float d1 = xf[j] - feat[0];
            float d2 = xf[j+1] - feat[0];
            if (d1 * d2 < 0) zc_second++;
        }
        feat[14] = (float)(zc_first - zc_second);
        // high-frequency energy ratio
        float energy_high = 0.0f, energy_total = 0.0f;
        for (int j = 0; j < 63; j++) energy_high += diff1[j] * diff1[j];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - feat[0];
            energy_total += d * d;
        }
        feat[15] = energy_high / (energy_total + 1e-8f);
        // normalize
        for (int j = 0; j < d; j++) {
            z[j] = (feat[j] - mean[j]) / std[j];
        }
        // linear classification
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < d; j++) s += z[j] * W[j * C + c];
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```