```hypothesis
Family: label-featlog (logistic regression on 10 handcrafted time-domain features).
Why: The anomalies (spike, level shift, frequency change) produce clear signatures in window statistics: spikes → large max |diff1|; level shifts → mean/variance change; frequency changes → autocorrelation and zero-crossing changes. A linear model on 10 robust features captures these better than per-position linear model (64 params) with far fewer parameters and lower inference cost.
Failure: If dev accuracy does not exceed label-linear by ≥1% (absolute) or inference cost per item is not lower.
```

```python
"""label-featlog: logistic regression on handcrafted features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464C4F47  # "FLOG"
FEATURE_NAMES = [
    "mean", "variance", "max", "min",
    "max_abs_diff1", "mean_abs_diff1",
    "max_abs_diff2", "mean_abs_diff2",
    "zero_crossings_diff1", "autocorr_lag1"
]
F = len(FEATURE_NAMES)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float64)
    for idx in range(n):
        x = X[idx].astype(np.float64)
        # 1 mean
        mean = x.mean()
        feat[idx, 0] = mean
        # 2 variance (population)
        var = ((x - mean) ** 2).mean()
        feat[idx, 1] = var
        # 3 max, 4 min
        feat[idx, 2] = x.max()
        feat[idx, 3] = x.min()
        # first differences
        diff1 = x[1:] - x[:-1]  # length 63
        abs_diff1 = np.abs(diff1)
        # 5 max_abs_diff1, 6 mean_abs_diff1
        feat[idx, 4] = abs_diff1.max()
        feat[idx, 5] = abs_diff1.mean()
        # second differences
        diff2 = x[2:] - 2 * x[1:-1] + x[:-2]  # length 62
        abs_diff2 = np.abs(diff2)
        # 7 max_abs_diff2, 8 mean_abs_diff2
        feat[idx, 6] = abs_diff2.max()
        feat[idx, 7] = abs_diff2.mean()
        # 9 zero crossings of diff1
        # sign changes where diff1[i] * diff1[i-1] < 0
        zc = ((diff1[1:] * diff1[:-1]) < 0).sum()
        feat[idx, 8] = zc
        # 10 autocorrelation lag 1
        if var > 0:
            ac = ((x[:-1] - mean) * (x[1:] - mean)).sum() / (var * 63)
        else:
            ac = 0.0
        feat[idx, 9] = ac
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # compute features
    Z = compute_features(X)
    # standardize features using training statistics
    mean_feat = Z.mean(axis=0)
    std_feat = Z.std(axis=0)
    std_feat[std_feat == 0] = 1.0
    Z = (Z - mean_feat) / std_feat
    Z = Z.astype(np.float32)
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, F) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.float32(0.0)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # sigmoid gradient
            logits = z @ W + b
            # stable sigmoid
            max_logits = np.maximum(logits, 0)
            log_exp = np.log1p(np.exp(-np.abs(logits))) + max_logits
            probs = np.exp(logits - log_exp)
            # gradient of logistic loss
            g = probs.copy()
            g[np.arange(len(yy)), yy] -= 1.0  # but yy is 0/1, need one-hot? Actually binary: g = probs - y
            # For binary, y in {0,1}, gradient = probs - y
            g = probs - yy.astype(np.float32)
            # gradients
            grad_W = (z.T @ g) / len(yy) + L2 * W
            grad_b = g.mean()
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights.bin
    # magic, d, F, then mean_feat[F], std_feat[F], W[F], b
    out = struct.pack("<3i", MAGIC, d, F)
    out += mean_feat.astype("<f4").tobytes()
    out += std_feat.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-featlog infer: ./infer weights.bin in.rec N
 * Computes 10 handcrafted features, standardizes, applies logistic regression.
 * Output: one byte per record (class 0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464C4F47) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1];
    int F = (int)hd[2];
    if (d != 64 || F != 10) { fprintf(stderr, "unexpected d=%d F=%d\n", d, F); return 3; }
    size_t expected = 12 + 4L * F * 3 + 4; // magic,d,F + mean[F],std[F],W[F] + b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }
    float *mean_feat = (float *)(hd + 3);
    float *std_feat = mean_feat + F;
    float *W = std_feat + F;
    float b = *(W + F);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[10];
    double xd[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // convert to double
        for (int j = 0; j < d; j++) xd[j] = (double)xi[j];
        // 1 mean
        double mean = 0.0;
        for (int j = 0; j < d; j++) mean += xd[j];
        mean /= d;
        feat[0] = mean;
        // 2 variance
        double var = 0.0;
        for (int j = 0; j < d; j++) { double diff = xd[j] - mean; var += diff * diff; }
        var /= d;
        feat[1] = var;
        // 3 max, 4 min
        double maxv = xd[0], minv = xd[0];
        for (int j = 1; j < d; j++) {
            if (xd[j] > maxv) maxv = xd[j];
            if (xd[j] < minv) minv = xd[j];
        }
        feat[2] = maxv;
        feat[3] = minv;
        // first differences
        double max_abs_diff1 = 0.0, sum_abs_diff1 = 0.0;
        double diff1[63];
        for (int j = 0; j < d - 1; j++) {
            double d1 = xd[j+1] - xd[j];
            diff1[j] = d1;
            double ad1 = d1 >= 0 ? d1 : -d1;
            sum_abs_diff1 += ad1;
            if (ad1 > max_abs_diff1) max_abs_diff1 = ad1;
        }
        feat[4] = max_abs_diff1;
        feat[5] = sum_abs_diff1 / (d - 1);
        // second differences
        double max_abs_diff2 = 0.0, sum_abs_diff2 = 0.0;
        for (int j = 0; j < d - 2; j++) {
            double d2 = xd[j+2] - 2*xd[j+1] + xd[j];
            double ad2 = d2 >= 0 ? d2 : -d2;
            sum_abs_diff2 += ad2;
            if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
        }
        feat[6] = max_abs_diff2;
        feat[7] = sum_abs_diff2 / (d - 2);
        // zero crossings of diff1
        int zc = 0;
        for (int j = 1; j < d - 1; j++) {
            if (diff1[j] * diff1[j-1] < 0) zc++;
        }
        feat[8] = (double)zc;
        // autocorrelation lag 1
        double ac = 0.0;
        if (var > 0) {
            double num = 0.0;
            for (int j = 0; j < d - 1; j++) {
                num += (xd[j] - mean) * (xd[j+1] - mean);
            }
            ac = num / (var * (d - 1));
        }
        feat[9] = ac;
        // standardize and compute logit
        double logit = b;
        for (int f = 0; f < F; f++) {
            double standardized = (feat[f] - mean_feat[f]) / std_feat[f];
            logit += standardized * W[f];
        }
        unsigned char pred = (logit > 0.0) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```