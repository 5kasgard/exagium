```hypothesis
Family: label-stats (handcrafted statistical features + logistic regression).
Why: The anomaly windows are noisy sinusoids with rare spikes, level shifts, or frequency changes.
     Raw per-byte linear models ignore temporal structure; a few robust statistics (mean, variance,
     total variation, zero crossings, autocorrelation) capture these anomalies effectively.
     A linear model on 10 normalized features is extremely fast at inference (microseconds) and
     should surpass label-linear accuracy on this signal-processing task.
Failure: If dev accuracy does not exceed label-linear by at least 1% (absolute), the family
         does not justify its existence.
```

```python
"""label-stats: handcrafted statistical features + logistic regression for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic = 0x53544154 ('STAT')
  uint32 n_features
  float32 feature_means[n_features]
  float32 feature_stds[n_features]
  float32 weights[n_features]
  float32 bias
"""
import json
import math
import struct
import sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 128
MAX_EPOCHS = 200
SAMPLES = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)  # 0..255
    # Center for some features
    xc = x - 127.5
    feats = np.zeros((n, 10), dtype=np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # first differences
    diff = xc[:, 1:] - xc[:, :-1]  # (n, 63)
    abs_diff = np.abs(diff)
    # 2: max absolute first difference
    feats[:, 2] = abs_diff.max(axis=1)
    # 3: mean absolute first difference
    feats[:, 3] = abs_diff.mean(axis=1)
    # 4: sum of squared first differences (total variation)
    feats[:, 4] = (diff * diff).sum(axis=1)
    # 5: zero crossings of centered signal (sign changes)
    signs = np.sign(xc)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 5] = zero_cross.astype(np.float32)
    # 6: autocorrelation at lag 1 (normalized)
    # corr = sum(xc_t * xc_{t+1}) / sum(xc^2)
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-8
    feats[:, 6] = num / den
    # 7: autocorrelation at lag 2
    num2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1)
    feats[:, 7] = num2 / den
    # 8: max value
    feats[:, 8] = x.max(axis=1)
    # 9: min value
    feats[:, 9] = x.min(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    # read training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # compute features
    F = compute_features(X_bytes)  # (n, 10)
    n_feat = F.shape[1]

    # normalize features (mean, std) on training set
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std  # (n, 10)

    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    C = card["classes"]  # 2
    # binary: weight vector for class 1 vs class 0
    w = np.zeros(n_feat, dtype=np.float32)
    b = np.zeros(1, dtype=np.float32)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid_grad(scores, y_true):
        # scores: (batch,) = Z @ w + b
        # gradient of binary cross-entropy: (sigmoid(scores) - y_true) / batch
        p = 1.0 / (1.0 + np.exp(-scores))
        g = (p - y_true) / len(y_true)
        return g.astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ w + b[0]
            g = sigmoid_grad(scores, yy)
            grad_w = z.T @ g + L2 * w
            grad_b = g.sum()
            grads = [grad_w, np.array([grad_b], dtype=np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x53544154  # 'STAT'
    out = struct.pack("<2I", magic, n_feat)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stats infer.c
 * ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each, computes 10 features, normalizes, applies logistic regression.
 * Output: one byte per record (0 or 1). */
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
    if (nw < 8 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1];
    if (n_feat != 10) { fprintf(stderr, "expected 10 features, got %d\n", n_feat); return 3; }
    float *f_mean = (float *)(hd + 2);
    float *f_std = f_mean + n_feat;
    float *w = f_std + n_feat;
    float *b = w + n_feat;
    long expected = 8 + 4L * (3 * n_feat + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum_sq = 0.0f;
        float max_val = -1e9f, min_val = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum_sq += v * v;
            if (v > max_val) max_val = v;
            if (v < min_val) min_val = v;
        }
        float mean = sum / 64.0f;
        float variance = sum_sq / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 0);

        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f, sum_sq_diff = 0.0f;
        int zero_cross = 0;
        float ac1_num = 0.0f, ac2_num = 0.0f;
        float den = 0.0f;
        // centered signal
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xi[j] - 127.5f;

        for (int j = 0; j < 64; j++) {
            den += xc[j] * xc[j];
        }
        den += 1e-8f;

        for (int j = 0; j < 63; j++) {
            float d = xc[j + 1] - xc[j];
            float ad = fabsf(d);
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_abs_diff += ad;
            sum_sq_diff += d * d;
            if (xc[j] * xc[j + 1] < 0) zero_cross++;
            ac1_num += xc[j] * xc[j + 1];
        }
        for (int j = 0; j < 62; j++) {
            ac2_num += xc[j] * xc[j + 2];
        }

        float feats[10];
        feats[0] = mean;
        feats[1] = std;
        feats[2] = max_abs_diff;
        feats[3] = sum_abs_diff / 63.0f;
        feats[4] = sum_sq_diff;
        feats[5] = (float)zero_cross;
        feats[6] = ac1_num / den;
        feats[7] = ac2_num / den;
        feats[8] = max_val;
        feats[9] = min_val;

        // normalize and compute score
        float score = b[0];
        for (int f = 0; f < 10; f++) {
            float z = (feats[f] - f_mean[f]) / f_std[f];
            score += z * w[f];
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```