```hypothesis
Family: label-stat. Computes 13 handcrafted statistical features from the 64-byte window (mean, std, range, max diff, half-window mean diff, zero-crossing rate, autocorrelations at lags 1/2/4, total variation, peak count) followed by a logistic regression. These features directly target the three anomaly types: spike (max diff, peak count), level shift (half-window mean diff), frequency change (zero-crossings, autocorrelations). The model is extremely fast at inference (O(64) feature extraction + 13x2 dot product) and deterministic. If dev accuracy does not beat label-linear, the features are insufficient or the linear per-position model already captures the anomalies.
```

```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
F = 13  # number of features
H = 0   # no hidden layer

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(buf):
    """buf: bytes of length 64 -> np.array of 13 float64 features."""
    x = np.frombuffer(buf, dtype=np.uint8).astype(np.float64)
    n = 64
    mean = x.mean()
    std = x.std()
    max_val = x.max()
    min_val = x.min()
    range_val = max_val - min_val
    diffs = np.abs(np.diff(x))
    max_abs_diff = diffs.max()
    mean_first = x[:32].mean()
    mean_second = x[32:].mean()
    mean_diff = mean_first - mean_second
    xc = x - mean
    zero_cross = np.sum((xc[:-1] * xc[1:]) < 0)
    zero_cross_rate = zero_cross / 63.0
    def autocorr(lag):
        if lag >= n:
            return 0.0
        num = np.sum(xc[lag:] * xc[:-lag])
        den = np.sum(xc * xc)
        return num / den if den != 0 else 0.0
    ac1 = autocorr(1)
    ac2 = autocorr(2)
    ac4 = autocorr(4)
    total_var = diffs.sum()
    peaks = 0
    for i in range(1, n-1):
        if x[i] > x[i-1] and x[i] > x[i+1]:
            peaks += 1
    return np.array([mean, std, max_val, min_val, range_val, max_abs_diff,
                     mean_diff, zero_cross_rate, ac1, ac2, ac4, total_var, peaks],
                    dtype=np.float64)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    C = card["classes"]

    X_raw = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_raw)

    # Compute features for all training records
    Z = np.stack([compute_features(rec) for rec in X_raw]).astype(np.float32)  # (n, F)

    # Standardize features using training statistics
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    # Linear model: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin: magic, F, H, C; then f_mean[F], f_std[F], W[F*C], b[C]
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes 13 statistical features per 64-byte window, standardizes, linear classification. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x53544154
#define F 13
#define H 0
#define C 2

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

static void compute_features(const unsigned char *buf, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)buf[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float std = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; std += d * d; }
    std = sqrtf(std / 64.0f);
    float max_val = x[0], min_val = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > max_val) max_val = x[i];
        if (x[i] < min_val) min_val = x[i];
    }
    float range_val = max_val - min_val;
    float max_abs_diff = 0.0f;
    float total_var = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(x[i] - x[i-1]);
        total_var += d;
        if (d > max_abs_diff) max_abs_diff = d;
    }
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_second += x[i];
    mean_first /= 32.0f; mean_second /= 32.0f;
    float mean_diff = mean_first - mean_second;
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    int zero_cross = 0;
    for (int i = 1; i < 64; i++) if (xc[i-1] * xc[i] < 0.0f) zero_cross++;
    float zero_cross_rate = zero_cross / 63.0f;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    auto autocorr = [&](int lag) -> float {
        if (lag >= 64) return 0.0f;
        float num = 0.0f;
        for (int i = lag; i < 64; i++) num += xc[i] * xc[i-lag];
        return (denom != 0.0f) ? num / denom : 0.0f;
    };
    float ac1 = autocorr(1);
    float ac2 = autocorr(2);
    float ac4 = autocorr(4);
    int peaks = 0;
    for (int i = 1; i < 63; i++) if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = max_val;
    feat[3] = min_val;
    feat[4] = range_val;
    feat[5] = max_abs_diff;
    feat[6] = mean_diff;
    feat[7] = zero_cross_rate;
    feat[8] = ac1;
    feat[9] = ac2;
    feat[10] = ac4;
    feat[11] = total_var;
    feat[12] = (float)peaks;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int f = hd[1], h = hd[2], c = hd[3];
    if (f != F || h != H || c != C) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F];
    float logits[C];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // standardize
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        // linear
        for (int cl = 0; cl < C; cl++) {
            float sum = b[cl];
            for (int j = 0; j < F; j++) sum += feat[j] * W[j * C + cl];
            logits[cl] = sum;
        }
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```