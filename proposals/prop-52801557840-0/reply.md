```hypothesis
Family: label-stat (statistical features + linear classifier). The 64-sample windows contain injected anomalies (spike, level shift, frequency change) that manifest as global statistical deviations rather than position-specific patterns. Eight handcrafted features (mean, std, max, min, mean/max of 1st and 2nd differences) capture these anomalies invariantly. A linear classifier on these normalized features should outperform per-position logistic regression (label-linear) because anomalies are position-random. If dev accuracy does not exceed label-linear, the features are insufficiently discriminative.
```

```python
"""label-stat: statistical features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (float32): mean, std, max, min, mean|diff1|, max|diff1|, mean|diff2|, max|diff2|.
Linear softmax with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights format: magic 0x53544154, int32 F=8, C=2; float32 mean[8], std[8], W[8*2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 8  # number of features
C = 2  # classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    x = X.astype(np.float32)
    # mean, std
    feat[:, 0] = x.mean(axis=1)
    feat[:, 1] = x.std(axis=1)
    # max, min
    feat[:, 2] = x.max(axis=1)
    feat[:, 3] = x.min(axis=1)
    # first differences
    d1 = np.abs(x[:, 1:] - x[:, :-1])  # (n, 63)
    feat[:, 4] = d1.mean(axis=1)
    feat[:, 5] = d1.max(axis=1)
    # second differences
    d2 = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2])  # (n, 62)
    feat[:, 6] = d2.mean(axis=1)
    feat[:, 7] = d2.max(axis=1)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    feat = compute_features(X)
    # standardize per feature
    f_mean = feat.mean(axis=0)
    f_std = feat.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((feat - f_mean) / f_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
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

    # pack weights
    out = struct.pack("<3i", 0x53544154, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major: F*C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1).
 * Weights: magic 0x53544154, int32 F=8, C=2; float32 mean[8], std[8], W[8*2], b[2]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + (size_t)F * 4 * 2 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;   // row-major F*C
    const float *b    = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], norm[8], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = (float)xi[j];

        // mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += f[j];
        feat[0] = sum / 64.0f;

        // std
        float sum_sq = 0.0f;
        for (int j = 0; j < 64; j++) { float d = f[j] - feat[0]; sum_sq += d * d; }
        feat[1] = sqrtf(sum_sq / 64.0f);

        // max, min
        float mx = f[0], mn = f[0];
        for (int j = 1; j < 64; j++) { if (f[j] > mx) mx = f[j]; if (f[j] < mn) mn = f[j]; }
        feat[2] = mx; feat[3] = mn;

        // first differences
        float d1_sum = 0.0f, d1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(f[j+1] - f[j]);
            d1_sum += d;
            if (d > d1_max) d1_max = d;
        }
        feat[4] = d1_sum / 63.0f;
        feat[5] = d1_max;

        // second differences
        float d2_sum = 0.0f, d2_max = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(f[j+2] - 2.0f*f[j+1] + f[j]);
            d2_sum += d;
            if (d > d2_max) d2_max = d;
        }
        feat[6] = d2_sum / 62.0f;
        feat[7] = d2_max;

        // normalize
        for (int j = 0; j < 8; j++) norm[j] = (feat[j] - mean[j]) / std[j];

        // linear scores
        for (int c = 0; c < 2; c++) scores[c] = b[c];
        for (int j = 0; j < 8; j++) {
            float v = norm[j];
            scores[0] += v * W[j*2 + 0];
            scores[1] += v * W[j*2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```