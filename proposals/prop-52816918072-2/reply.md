```hypothesis
Family: anomlog (anomaly logistic on hand-crafted time-domain features).
Why: The three anomaly types (spike, level shift, frequency change) manifest distinctly in mean, variance, first/second differences, and short-lag autocorrelations. A logistic regression on 8 such features captures these better than per-position linear models, at far lower cost than CNNs. Features are computed in one pass with integer accumulators.
Failure signal: dev accuracy < 0.970 or instructions/item > 5000.
```
```python
"""anomlog: logistic regression on 8 time-domain features for anomaly detection.
Features (per 64-byte window): sum, sum_sq, max|diff1|, sum|diff1|, max|diff2|, sum|diff2|, sum(x[i]x[i-1]), sum(x[i]x[i-2]).
Standardized on training set, trained with Adam (same hyperparams as label-linear)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4C  # "ANOL"
N_FEAT, N_CLASSES = 8, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    f[:, 0] = x.sum(axis=1)                           # sum
    f[:, 1] = (x * x).sum(axis=1)                     # sum_sq
    d1 = np.abs(np.diff(x, axis=1))                   # (n, 63)
    f[:, 2] = d1.max(axis=1)                          # max|diff1|
    f[:, 3] = d1.sum(axis=1)                          # sum|diff1|
    d2 = np.abs(np.diff(x, n=2, axis=1))              # (n, 62)
    f[:, 4] = d2.max(axis=1)                          # max|diff2|
    f[:, 5] = d2.sum(axis=1)                          # sum|diff2|
    f[:, 6] = (x[:, 1:] * x[:, :-1]).sum(axis=1)      # lag1 numerator
    f[:, 7] = (x[:, 2:] * x[:, :-2]).sum(axis=1)      # lag2 numerator
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASSES and X.shape[1] == 64

    F = compute_features(X)
    # Standardize features
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    Z = ((F - mean) / std).astype(np.float32)
    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin: magic, n_feat, n_classes, mean[8], inv_std[8], W[8][2], b[2]
    inv_std = (1.0 / std).astype(np.float32)
    mean = mean.astype(np.float32)
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASSES)
    out += mean.tobytes() + inv_std.tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomlog infer: ./infer weights.bin in.rec N
 * 8 features -> logistic regression (2 classes). One pass, integer accumulators. */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4C) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 8 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 8L * n_feat * sizeof(float) + (long)n_feat * n_class * sizeof(float) + n_class * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *inv_std = mean + n_feat;
    const float *W = inv_std + n_feat;
    const float *b = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], z[8], logit[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // One-pass feature computation (integers where possible)
        long sum = 0, sum_sq = 0;
        long sum_abs_d1 = 0, sum_abs_d2 = 0;
        int max_abs_d1 = 0, max_abs_d2 = 0;
        long sum_lag1 = 0, sum_lag2 = 0;
        int prev1 = xi[0], prev2 = 0;
        for (int j = 1; j < 64; j++) {
            int cur = xi[j];
            int d1 = cur - prev1; if (d1 < 0) d1 = -d1;
            sum_abs_d1 += d1;
            if (d1 > max_abs_d1) max_abs_d1 = d1;
            if (j >= 2) {
                int d2 = cur - 2 * prev1 + prev2; if (d2 < 0) d2 = -d2;
                sum_abs_d2 += d2;
                if (d2 > max_abs_d2) max_abs_d2 = d2;
                sum_lag2 += (long)cur * prev2;
            }
            sum_lag1 += (long)cur * prev1;
            prev2 = prev1;
            prev1 = cur;
        }
        for (int j = 0; j < 64; j++) {
            int v = xi[j];
            sum += v;
            sum_sq += (long)v * v;
        }

        feat[0] = (float)sum;
        feat[1] = (float)sum_sq;
        feat[2] = (float)max_abs_d1;
        feat[3] = (float)sum_abs_d1;
        feat[4] = (float)max_abs_d2;
        feat[5] = (float)sum_abs_d2;
        feat[6] = (float)sum_lag1;
        feat[7] = (float)sum_lag2;

        // Normalize and classify
        for (int c = 0; c < 2; c++) logit[c] = b[c];
        for (int f = 0; f < 8; f++) {
            z[f] = (feat[f] - mean[f]) * inv_std[f];
            for (int c = 0; c < 2; c++) logit[c] += z[f] * W[(long)f * 2 + c];
        }
        unsigned char best = (logit[1] > logit[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```