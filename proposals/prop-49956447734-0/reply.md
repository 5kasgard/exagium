```hypothesis
Family: label-feat-mlp (16 handcrafted time-series features + 1-hidden-layer MLP).
Why: The anomalies (spike, level shift, frequency change) manifest in local statistics (mean, variance, differences, autocorrelation) that a per-byte linear model cannot capture efficiently. A fixed 16-feature extractor (mean, std, min, max, 1st/2nd diff stats, lag-1/2/3 autocorr, zero-crossings, peaks, valleys) reduces 64 bytes to a compact representation where a tiny MLP (16→16→2) separates classes with far fewer parameters and lower inference cost than label-linear's 64×256 lookup tables.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or inference instructions/item ≥ label-linear.
```

```python
"""label-feat-mlp: 16 handcrafted features + 1-hidden-layer MLP (16 hidden units).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x46454154 ("FEAT")
  int32  d=16, H=16, C=2
  float32 W1[d*H], b1[H], W2[H*C], b2[C]  (row-major)
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H, C = 16, 2
D = 16  # number of handcrafted features
MAGIC = 0x46454154  # "FEAT"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 16) float32 features."""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float64)  # work in double for stability
    feats = np.zeros((n, D), dtype=np.float64)

    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)

    # first differences (63)
    diff1 = X[:, 1:] - X[:, :-1]
    feats[:, 4] = diff1.mean(axis=1)
    feats[:, 5] = diff1.std(axis=1)
    feats[:, 6] = np.abs(diff1).max(axis=1)

    # second differences (62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats[:, 7] = diff2.mean(axis=1)
    feats[:, 8] = diff2.std(axis=1)
    feats[:, 9] = np.abs(diff2).max(axis=1)

    # autocorrelation at lag 1,2,3 (using biased estimator for speed)
    for lag, col in [(1, 10), (2, 11), (3, 12)]:
        x_lag = X[:, :-lag]
        x_cur = X[:, lag:]
        mu = X.mean(axis=1, keepdims=True)
        num = ((x_lag - mu) * (x_cur - mu)).sum(axis=1)
        den = ((X - mu) ** 2).sum(axis=1)
        feats[:, col] = np.where(den > 0, num / den, 0.0)

    # zero crossings in first differences (sign changes)
    sign = np.sign(diff1)
    zc = ((sign[:, :-1] * sign[:, 1:]) < 0).sum(axis=1)
    feats[:, 13] = zc

    # peaks and valleys in original signal (local extrema)
    # peak: x[i] > x[i-1] and x[i] > x[i+1]
    peaks = ((X[:, 1:-1] > X[:, :-2]) & (X[:, 1:-1] > X[:, 2:])).sum(axis=1)
    valleys = ((X[:, 1:-1] < X[:, :-2]) & (X[:, 1:-1] < X[:, 2:])).sum(axis=1)
    feats[:, 14] = peaks
    feats[:, 15] = valleys

    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X_bytes)  # (n, 16) float32
    n, d = Z.shape
    assert d == D

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<I3i", MAGIC, D, H, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-mlp inference: ./infer weights.bin in.rec N
 * Each input record = 64 bytes. Output = 1 byte class (0/1).
 * Weights format (little-endian):
 *   uint32 magic=0x46454154 ("FEAT")
 *   int32 d=16, H=16, C=2
 *   float32 W1[d*H], b1[H], W2[H*C], b2[C] (row-major)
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

/* compute 16 features from 64 uint8 samples into float[16] */
static void compute_features(const unsigned char *x, float *feat) {
    double sum = 0.0, sum2 = 0.0;
    double minv = 255.0, maxv = 0.0;
    for (int i = 0; i < 64; ++i) {
        double v = x[i];
        sum += v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    double mean = sum / 64.0;
    for (int i = 0; i < 64; ++i) {
        double d = x[i] - mean;
        sum2 += d * d;
    }
    double std = sqrt(sum2 / 64.0);

    feat[0] = (float)mean;
    feat[1] = (float)std;
    feat[2] = (float)minv;
    feat[3] = (float)maxv;

    /* first differences */
    double diff1[63];
    double sum_d1 = 0.0, sum2_d1 = 0.0, max_abs_d1 = 0.0;
    for (int i = 0; i < 63; ++i) {
        double d = x[i+1] - x[i];
        diff1[i] = d;
        sum_d1 += d;
        double ad = fabs(d);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    double mean_d1 = sum_d1 / 63.0;
    for (int i = 0; i < 63; ++i) {
        double d = diff1[i] - mean_d1;
        sum2_d1 += d * d;
    }
    double std_d1 = sqrt(sum2_d1 / 63.0);
    feat[4] = (float)mean_d1;
    feat[5] = (float)std_d1;
    feat[6] = (float)max_abs_d1;

    /* second differences */
    double diff2[62];
    double sum_d2 = 0.0, sum2_d2 = 0.0, max_abs_d2 = 0.0;
    for (int i = 0; i < 62; ++i) {
        double d = diff1[i+1] - diff1[i];
        diff2[i] = d;
        sum_d2 += d;
        double ad = fabs(d);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    double mean_d2 = sum_d2 / 62.0;
    for (int i = 0; i < 62; ++i) {
        double d = diff2[i] - mean_d2;
        sum2_d2 += d * d;
    }
    double std_d2 = sqrt(sum2_d2 / 62.0);
    feat[7] = (float)mean_d2;
    feat[8] = (float)std_d2;
    feat[9] = (float)max_abs_d2;

    /* autocorrelation lag 1,2,3 */
    for (int lag = 1, col = 10; lag <= 3; ++lag, ++col) {
        double num = 0.0, den = sum2;  // den = sum((x-mean)^2) already computed
        for (int i = 0; i < 64 - lag; ++i) {
            num += (x[i] - mean) * (x[i+lag] - mean);
        }
        feat[col] = (den > 0.0) ? (float)(num / den) : 0.0f;
    }

    /* zero crossings in diff1 */
    int zc = 0;
    for (int i = 0; i < 62; ++i) {
        if (diff1[i] * diff1[i+1] < 0.0) ++zc;
    }
    feat[13] = (float)zc;

    /* peaks and valleys in original signal */
    int peaks = 0, valleys = 0;
    for (int i = 1; i < 63; ++i) {
        if (x[i] > x[i-1] && x[i] > x[i+1]) ++peaks;
        if (x[i] < x[i-1] && x[i] < x[i+1]) ++valleys;
    }
    feat[14] = (float)peaks;
    feat[15] = (float)valleys;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)hdr[1], H = (int32_t)hdr[2], C = (int32_t)hdr[3];
    if (d != 16 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4L * ((long)d * H + H + (long)H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hdr + 4);
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float hidden[16];
    float scores[2];

    for (long i = 0; i < N; ++i) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);

        /* hidden layer: ReLU(W1^T * feat + b1) */
        for (int h = 0; h < H; ++h) {
            float acc = b1[h];
            for (int j = 0; j < d; ++j) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < C; ++c) {
            float acc = b2[c];
            for (int h = 0; h < H; ++h) acc += hidden[h] * W2[(long)h * C + c];
            scores[c] = acc;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```