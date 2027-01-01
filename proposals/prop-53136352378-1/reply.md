```hypothesis
Family: feat-linear (handcrafted temporal features + logistic regression).
Why: The anomaly types (spike, level shift, frequency change) create distinct signatures in
differences, autocorrelation, and zero-crossings that per-byte linear models miss. A small
set of 16 handcrafted features captures these patterns with far fewer parameters (66 floats
vs 16K) and lower inference cost. Expect >0.975 dev accuracy at <2000 instructions/item.
Failure signal: dev accuracy ≤ label-linear (0.9695) or inference cost > label-linear.
```

```python
"""feat-linear: handcrafted temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic(0x464C31), F, C; float32 feat_mean[F], feat_std[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464C31  # "FL1"
F = 16  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, F) float32 features."""
    n, d = X.shape
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)

    # 0: mean, 1: std
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1) + 1e-6

    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    feats[:, 2] = diff.mean(axis=1)        # diff_mean
    feats[:, 3] = diff.std(axis=1) + 1e-6  # diff_std
    feats[:, 4] = diff.max(axis=1)         # diff_max
    feats[:, 5] = diff.min(axis=1)         # diff_min

    # second differences
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    feats[:, 6] = diff2.mean(axis=1)
    feats[:, 7] = diff2.std(axis=1) + 1e-6
    feats[:, 8] = diff2.max(axis=1)
    feats[:, 9] = diff2.min(axis=1)

    # autocorrelations at lags 1,2,4,8
    for idx, lag in enumerate([1, 2, 4, 8]):
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        num = ((x1 - feats[:, 0:1]) * (x2 - feats[:, 0:1])).sum(axis=1)
        den = ((x - feats[:, 0:1]) ** 2).sum(axis=1) + 1e-6
        feats[:, 10 + idx] = num / den

    # zero-crossing rates
    zc_signal = ((x[:, 1:] - 128) * (x[:, :-1] - 128) < 0).sum(axis=1) / 63.0
    zc_diff = ((diff[:, 1:]) * (diff[:, :-1]) < 0).sum(axis=1) / 62.0
    feats[:, 14] = zc_signal
    feats[:, 15] = zc_diff

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X)  # (n, F)
    n, f = Z.shape
    assert f == F

    # Standardize features on training data
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Logistic regression: W[F][C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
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
            # gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, C; feat_mean[F], feat_std[F], W[F][C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-linear inference: ./infer weights.bin in.rec N
 * Extracts 16 temporal features, normalizes, applies logistic regression. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Feature 0: mean, 1: std
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        feat[0] = mean;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        feat[1] = sqrtf(var / 64.0f) + 1e-6f;

        // First differences
        float diff[63];
        float diff_sum = 0.0f, diff_max = -1e9f, diff_min = 1e9f;
        for (int j = 0; j < 63; j++) {
            diff[j] = xf[j+1] - xf[j];
            diff_sum += diff[j];
            if (diff[j] > diff_max) diff_max = diff[j];
            if (diff[j] < diff_min) diff_min = diff[j];
        }
        float diff_mean = diff_sum / 63.0f;
        feat[2] = diff_mean;
        float diff_var = 0.0f;
        for (int j = 0; j < 63; j++) { float d = diff[j] - diff_mean; diff_var += d * d; }
        feat[3] = sqrtf(diff_var / 63.0f) + 1e-6f;
        feat[4] = diff_max;
        feat[5] = diff_min;

        // Second differences
        float diff2[62];
        float diff2_sum = 0.0f, diff2_max = -1e9f, diff2_min = 1e9f;
        for (int j = 0; j < 62; j++) {
            diff2[j] = diff[j+1] - diff[j];
            diff2_sum += diff2[j];
            if (diff2[j] > diff2_max) diff2_max = diff2[j];
            if (diff2[j] < diff2_min) diff2_min = diff2[j];
        }
        float diff2_mean = diff2_sum / 62.0f;
        feat[6] = diff2_mean;
        float diff2_var = 0.0f;
        for (int j = 0; j < 62; j++) { float d = diff2[j] - diff2_mean; diff2_var += d * d; }
        feat[7] = sqrtf(diff2_var / 62.0f) + 1e-6f;
        feat[8] = diff2_max;
        feat[9] = diff2_min;

        // Autocorrelations at lags 1,2,4,8
        float den = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; den += d * d; }
        den += 1e-6f;
        int lags[4] = {1, 2, 4, 8};
        for (int li = 0; li < 4; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) {
                num += (xf[j] - mean) * (xf[j + lag] - mean);
            }
            feat[10 + li] = num / den;
        }

        // Zero-crossing rates
        int zc_signal = 0;
        for (int j = 0; j < 63; j++) {
            if ((xf[j] - 128.0f) * (xf[j+1] - 128.0f) < 0.0f) zc_signal++;
        }
        feat[14] = (float)zc_signal / 63.0f;

        int zc_diff = 0;
        for (int j = 0; j < 62; j++) {
            if (diff[j] * diff[j+1] < 0.0f) zc_diff++;
        }
        feat[15] = (float)zc_diff / 62.0f;

        // Normalize features
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Linear classification
        for (int c = 0; c < C; c++) {
            score[c] = b[c];
            for (int f = 0; f < F; f++) {
                score[c] += feat[f] * W[(long)f * C + c];
            }
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```