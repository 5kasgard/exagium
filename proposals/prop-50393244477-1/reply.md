```hypothesis
Family: label-features (handcrafted features + logistic regression).
Why: Anomalies (spike, level shift, frequency change) in sinusoidal signals are better captured by statistical features (mean, std, max diff, zero-crossings, autocorrelation) than per-sample linear weights.
Failure: If dev accuracy <= label-linear, or if feature computation cost exceeds label-linear's per-item cost.
```

```python
"""label-features: handcrafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # 'FEAT'
NUM_FEATS = 9
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):  # x: uint8 array of length 64
    xf = x.astype(np.float64)
    mean = xf.mean()
    std = xf.std()
    maxv = xf.max()
    minv = xf.min()
    diff = np.abs(np.diff(xf))
    max_abs_diff = diff.max() if len(diff) else 0.0
    mean_abs_diff = diff.mean() if len(diff) else 0.0
    centered = xf - 127.5
    zc = np.sum(centered[1:] * centered[:-1] < 0)
    zc_rate = zc / 63.0
    diff2 = np.diff(xf, n=2)
    sum_sq_diff2 = np.sum(diff2**2) if len(diff2) else 0.0
    if std > 0:
        acf1 = np.sum((xf[1:] - mean) * (xf[:-1] - mean)) / (63 * std**2)
    else:
        acf1 = 0.0
    return np.array([mean, std, maxv, minv, max_abs_diff, mean_abs_diff, zc_rate, sum_sq_diff2, acf1], dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features for all samples
    feats = np.zeros((n, NUM_FEATS), dtype=np.float64)
    for i in range(n):
        feats[i] = compute_features(X_bytes[i])

    # Normalize features
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std
    Z = Z.astype(np.float32)

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NUM_FEATS, C)) * math.sqrt(6.0 / NUM_FEATS)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    out = struct.pack("<3i", MAGIC, NUM_FEATS, C)
    out += feat_mean.astype(np.float32).tobytes()
    out += feat_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-features infer: handcrafted features + logistic regression.
 * ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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

static void compute_features(const unsigned char *bytes, double *feat) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = (double)bytes[i];
    double sum = 0.0;
    for (int i = 0; i < 64; i++) sum += x[i];
    double mean = sum / 64.0;
    double var = 0.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; var += d*d; }
    double std = sqrt(var / 64.0);
    double maxv = x[0], minv = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] > maxv) maxv = x[i]; if (x[i] < minv) minv = x[i]; }
    double max_abs_diff = 0.0, sum_abs_diff = 0.0;
    for (int i = 1; i < 64; i++) { double d = fabs(x[i] - x[i-1]); if (d > max_abs_diff) max_abs_diff = d; sum_abs_diff += d; }
    double mean_abs_diff = sum_abs_diff / 63.0;
    int zc = 0;
    for (int i = 1; i < 64; i++) { double c1 = x[i] - 127.5; double c0 = x[i-1] - 127.5; if (c1 * c0 < 0) zc++; }
    double zc_rate = (double)zc / 63.0;
    double sum_sq_diff2 = 0.0;
    for (int i = 2; i < 64; i++) { double d2 = x[i] - 2*x[i-1] + x[i-2]; sum_sq_diff2 += d2*d2; }
    double acf1 = 0.0;
    if (std > 0) {
        double cov = 0.0;
        for (int i = 1; i < 64; i++) cov += (x[i] - mean) * (x[i-1] - mean);
        acf1 = cov / (63 * std * std);
    }
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = max_abs_diff;
    feat[5] = mean_abs_diff;
    feat[6] = zc_rate;
    feat[7] = sum_sq_diff2;
    feat[8] = acf1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int num_feats = hdr[1], C = hdr[2];
    if (num_feats != 9 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (num_feats * 2 + num_feats * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    float *fmean = (float *)(hdr + 3);
    float *fstd  = fmean + num_feats;
    float *W     = fstd + num_feats;
    float *b     = W + num_feats * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feats[9];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < num_feats; f++) {
            float norm = (fstd[f] > 0) ? (float)((feats[f] - fmean[f]) / fstd[f]) : 0.0f;
            for (int c = 0; c < C; c++) scores[c] += norm * W[f * C + c];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```