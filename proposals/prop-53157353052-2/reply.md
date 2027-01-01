```hypothesis
Anomaly windows are 64-sample quantized sinusoids with rare spikes, level shifts, or frequency changes. Per-byte linear models (label-linear) ignore temporal structure. A tiny feature extractor (moments, autocorrelations, first-difference stats) captures these anomalies in 11 scalars; a linear classifier on top is far smaller and faster than the 64×256 lookup tables. If dev accuracy does not exceed label-linear (~0.97) or inference cost is not lower, the approach fails.
```

```python
"""Feature-based linear anomaly detector (featlog2).
Train: python3 -s -P train.py card.json train.in train.key weights.bin
Features (11 per window): mean, variance, skewness, kurtosis,
autocorr lags 1-5, mean & variance of first differences.
Linear softmax classifier with Adam, L2, fixed seed. Deterministic.
Weights file: magic, n_feat, n_class, feat_mean[11], feat_std[11], W[11,2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454132  # "FEA2"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_float(arr):
    """Convert quantized bytes back to approximate float: (b/255)*8 - 4."""
    return (arr.astype(np.float64) / 255.0) * 8.0 - 4.0


def compute_features(x):  # x: (n, 64) float64
    n = x.shape[0]
    feats = np.zeros((n, 11), dtype=np.float64)
    # 0: mean, 1: variance
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.var(axis=1)
    # 2: skewness, 3: kurtosis (excess)
    xc = x - feats[:, 0:1]
    m2 = feats[:, 1:2]
    m3 = (xc ** 3).mean(axis=1)
    m4 = (xc ** 4).mean(axis=1)
    feats[:, 2] = m3 / (m2 ** 1.5 + 1e-12)
    feats[:, 3] = m4 / (m2 ** 2 + 1e-12) - 3.0
    # 4-8: autocorr lags 1-5
    for lag in range(1, 6):
        if lag < 64:
            num = (xc[:, :-lag] * xc[:, lag:]).mean(axis=1)
            feats[:, 3 + lag] = num / (m2[:, 0] + 1e-12)
    # 9: mean of first diff, 10: var of first diff
    diff = x[:, 1:] - x[:, :-1]
    feats[:, 9] = diff.mean(axis=1)
    feats[:, 10] = diff.var(axis=1)
    return feats.astype(np.float32)


def softmax_grad(logits, y):
    """logits (n, C), y (n,) -> grad (n, C)"""
    maxlog = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - maxlog)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # convert to float and compute features
    X_float = bytes_to_float(X_bytes)
    feats = compute_features(X_float)  # (n, 11)
    # normalize features on training set
    f_mean = feats.mean(axis=0).astype(np.float32)
    f_std = feats.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = (feats - f_mean) / f_std  # (n, 11)
    k = Z.shape[1]
    # linear model
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            logits = z @ W + b
            g = softmax_grad(logits, yy)  # (B, C)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # write weights
    out = struct.pack("<3i", MAGIC, k, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlog2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x46454132) { fprintf(stderr, "bad magic\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (k != 11 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 12 + (size_t)k * 4 * 2 + (size_t)k * C * 4 + (size_t)C * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }
    float *f_mean = (float *)(wb + 12);
    float *f_std = f_mean + k;
    float *W = f_std + k;
    float *b = W + k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], z[11], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        /* convert bytes to float: (b/255)*8 - 4 */
        double xs[64];
        for (int j = 0; j < 64; j++) xs[j] = (xi[j] / 255.0) * 8.0 - 4.0;
        /* features */
        double mean = 0.0;
        for (int j = 0; j < 64; j++) mean += xs[j];
        mean /= 64.0;
        double var = 0.0, m3 = 0.0, m4 = 0.0;
        for (int j = 0; j < 64; j++) {
            double d = xs[j] - mean;
            double d2 = d * d;
            var += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        var /= 64.0;
        m3 /= 64.0;
        m4 /= 64.0;
        double std = sqrt(var + 1e-12);
        feat[0] = (float)mean;
        feat[1] = (float)var;
        feat[2] = (float)(m3 / (var * std + 1e-12));
        feat[3] = (float)(m4 / (var * var + 1e-12) - 3.0);
        /* autocorr lags 1-5 */
        for (int lag = 1; lag <= 5; lag++) {
            double num = 0.0;
            for (int j = 0; j < 64 - lag; j++) num += (xs[j] - mean) * (xs[j + lag] - mean);
            num /= (64 - lag);
            feat[3 + lag] = (float)(num / (var + 1e-12));
        }
        /* first diff mean & var */
        double diff_mean = 0.0, diff_var = 0.0;
        for (int j = 0; j < 63; j++) {
            double d = xs[j + 1] - xs[j];
            diff_mean += d;
        }
        diff_mean /= 63.0;
        for (int j = 0; j < 63; j++) {
            double d = xs[j + 1] - xs[j] - diff_mean;
            diff_var += d * d;
        }
        diff_var /= 63.0;
        feat[9] = (float)diff_mean;
        feat[10] = (float)diff_var;
        /* normalize */
        for (int j = 0; j < 11; j++) z[j] = (feat[j] - f_mean[j]) / f_std[j];
        /* linear logits */
        for (int c = 0; c < 2; c++) {
            double sum = b[c];
            for (int j = 0; j < 11; j++) sum += z[j] * W[j * 2 + c];
            logits[c] = (float)sum;
        }
        /* softmax argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```