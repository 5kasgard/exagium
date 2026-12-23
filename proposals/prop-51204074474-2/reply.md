```hypothesis
Family: label-stats (handcrafted statistical features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) strongly affect basic statistics of the 64-sample window: mean, variance, range, maximum step, and mean absolute step. These 5 features are position-invariant and capture the injected patterns more sample-efficiently than a per-position linear model. Inference cost is tiny: O(64) integer arithmetic + a 5-d dot product.
Failure: If dev accuracy does not exceed label-linear, the features are insufficient (e.g., frequency change needs more than mean_abs_diff) or the linear model already captures these patterns via per-position weights.
```

```python
"""label-stats: handcrafted statistical features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-4
BATCH = 64
EPOCHS = 200
MAGIC = 0x53544154  # "STAT"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (N, 64) uint8
    N = X.shape[0]
    f = np.zeros((N, 5), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std
    f[:, 2] = x.max(axis=1) - x.min(axis=1)        # range
    diff = np.abs(x[:, 1:] - x[:, :-1])            # (N, 63)
    f[:, 3] = diff.max(axis=1)                     # max step
    f[:, 4] = diff.mean(axis=1)                    # mean abs step
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Features
    F = compute_features(X)  # (N, 5)
    # Normalize
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std  # (N, 5)

    n, d = Z.shape
    rng = np.random.default_rng(SEED)
    # Logistic regression weights: (d,) and bias
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    # Adam state
    mw, mb = np.zeros_like(w), np.zeros_like(b)
    vw, vb = np.zeros_like(w), np.zeros_like(b)
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ w + b
            # Softmax for 2 classes: we use single logit for class 1, class 0 is -logit? Simpler: binary cross-entropy with sigmoid.
            # But the example uses softmax over C classes. We'll do the same: two logits via w0, w1? We have only one weight vector.
            # Let's use two-class softmax with weights (d,2) and bias (2). But we can keep it as one weight vector and bias for class 1, and class 0 fixed at 0.
            # Actually, we can do: logits_1 = z@w + b, logits_0 = 0. Then softmax.
            # Gradient: p1 = sigmoid(logits_1), then dL/dlogits_1 = p1 - y (if y in {0,1}).
            # That's equivalent to binary cross-entropy.
            p1 = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p1 - yy).astype(np.float32)  # (B,)
            gw = (z.T @ grad_logit) / len(yy) + L2 * w
            gb = grad_logit.mean() + L2 * b
            t += 1
            mw = 0.9 * mw + 0.1 * gw
            vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, then f_mean[d], f_std[d], w[d], b
    out = struct.pack("<2i", MAGIC, d)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stats infer: ./infer weights.bin in.rec N
 * Weights format: magic(0x53544154), d(int32), f_mean[d](float32), f_std[d](float32), w[d](float32), b(float32).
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24);
    if (d != 5) { fprintf(stderr, "unexpected d=%d\n", d); return 3; }
    long expected = 8 + 4L * d * 3 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *f_mean = (const float *)(wb + 8);
    const float *f_std  = f_mean + d;
    const float *w      = f_std  + d;
    const float *b      = w      + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[5];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features from 64 bytes
        float sum = 0.0f, sum2 = 0.0f;
        uint8_t maxv = 0, minv = 255;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v > maxv) maxv = (uint8_t)v;
            if (v < minv) minv = (uint8_t)v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float diff = (float)xi[j] - mean;
            sum2 += diff * diff;
        }
        float std = sqrtf(sum2 / 64.0f);
        float range = (float)(maxv - minv);

        float max_diff = 0.0f, sum_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float diff = fabsf((float)xi[j] - (float)xi[j-1]);
            if (diff > max_diff) max_diff = diff;
            sum_diff += diff;
        }
        float mean_abs_diff = sum_diff / 63.0f;

        feat[0] = mean; feat[1] = std; feat[2] = range; feat[3] = max_diff; feat[4] = mean_abs_diff;

        // Normalize and compute logit
        float logit = *b;
        for (int j = 0; j < d; j++) {
            logit += ((feat[j] - f_mean[j]) / f_std[j]) * w[j];
        }
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```