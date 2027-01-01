```hypothesis
Family: anomfeat3 (handcrafted temporal features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) are temporal patterns that a linear per-byte model misses. Cheap handcrafted features (differences, windowed statistics, zero-crossings) capture these patterns with few dimensions, allowing a tiny logistic regression to achieve high accuracy at very low inference cost.
Failure sign: If dev accuracy is below label-linear's 0.9695, the feature set is insufficient or the linear head cannot separate the classes.
```

```python
"""anomfeat3: handcrafted temporal features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
N_FEAT = 16
N_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):  # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)  # work in float
    feat = np.zeros((n, N_FEAT), dtype=np.float32)

    # 0: mean
    feat[:, 0] = X.mean(axis=1)
    # 1: std
    feat[:, 1] = X.std(axis=1)
    # 2: min
    feat[:, 2] = X.min(axis=1)
    # 3: max
    feat[:, 3] = X.max(axis=1)

    # first differences (63)
    d1 = X[:, 1:] - X[:, :-1]
    # 4: mean of d1
    feat[:, 4] = d1.mean(axis=1)
    # 5: std of d1
    feat[:, 5] = d1.std(axis=1)
    # 6: max of d1
    feat[:, 6] = d1.max(axis=1)
    # 7: min of d1
    feat[:, 7] = d1.min(axis=1)
    # 8: max absolute d1 (spike indicator)
    feat[:, 8] = np.abs(d1).max(axis=1)

    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    # 9: mean of d2
    feat[:, 9] = d2.mean(axis=1)
    # 10: std of d2
    feat[:, 10] = d2.std(axis=1)
    # 11: max of d2
    feat[:, 11] = d2.max(axis=1)
    # 12: min of d2
    feat[:, 12] = d2.min(axis=1)

    # 13: mean absolute first difference
    feat[:, 13] = np.abs(d1).mean(axis=1)
    # 14: mean absolute second difference
    feat[:, 14] = np.abs(d2).mean(axis=1)

    # 15: level shift (mean first half - mean second half)
    half = X.shape[1] // 2
    feat[:, 15] = X[:, :half].mean(axis=1) - X[:, half:].mean(axis=1)

    return feat


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # feature extraction
    Z = extract_features(X_bytes)  # (n, 16)

    # normalize features using training statistics
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z_norm = (Z - mean) / std

    n, d = Z_norm.shape
    rng = np.random.default_rng(SEED)

    # logistic regression weights
    W = (rng.uniform(-1, 1, (d, N_CLASSES)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(N_CLASSES, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for p, gr, (m, v) in zip(params, [grad_W, grad_b], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, n_feat, n_classes, mean[16], std[16], W[16*2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASSES)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomfeat3 infer: handcrafted features + logistic regression.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 16 || n_class != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12L + 4L * (n_feat + n_feat + n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + n_feat;
    const float *W = std + n_feat;
    const float *b = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], znorm[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 0: mean */
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        /* 1: std */
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        /* 2: min, 3: max */
        float mn = xf[0], mx = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < mn) mn = xf[j]; if (xf[j] > mx) mx = xf[j]; }
        feat[2] = mn; feat[3] = mx;

        /* first differences */
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];

        /* 4: mean d1 */
        sum = 0.0f; for (int j = 0; j < 63; j++) sum += d1[j]; feat[4] = sum / 63.0f;
        /* 5: std d1 */
        var = 0.0f; for (int j = 0; j < 63; j++) { float d = d1[j] - feat[4]; var += d * d; } feat[5] = sqrtf(var / 63.0f);
        /* 6: max d1, 7: min d1, 8: max |d1| */
        float d1_max = d1[0], d1_min = d1[0], d1_absmax = fabsf(d1[0]);
        for (int j = 1; j < 63; j++) {
            if (d1[j] > d1_max) d1_max = d1[j];
            if (d1[j] < d1_min) d1_min = d1[j];
            float a = fabsf(d1[j]); if (a > d1_absmax) d1_absmax = a;
        }
        feat[6] = d1_max; feat[7] = d1_min; feat[8] = d1_absmax;

        /* second differences */
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        /* 9: mean d2 */
        sum = 0.0f; for (int j = 0; j < 62; j++) sum += d2[j]; feat[9] = sum / 62.0f;
        /* 10: std d2 */
        var = 0.0f; for (int j = 0; j < 62; j++) { float d = d2[j] - feat[9]; var += d * d; } feat[10] = sqrtf(var / 62.0f);
        /* 11: max d2, 12: min d2 */
        float d2_max = d2[0], d2_min = d2[0];
        for (int j = 1; j < 62; j++) { if (d2[j] > d2_max) d2_max = d2[j]; if (d2[j] < d2_min) d2_min = d2[j]; }
        feat[11] = d2_max; feat[12] = d2_min;

        /* 13: mean |d1| */
        sum = 0.0f; for (int j = 0; j < 63; j++) sum += fabsf(d1[j]); feat[13] = sum / 63.0f;
        /* 14: mean |d2| */
        sum = 0.0f; for (int j = 0; j < 62; j++) sum += fabsf(d2[j]); feat[14] = sum / 62.0f;

        /* 15: level shift (mean first 32 - mean last 32) */
        float sum1 = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 32; j++) sum1 += xf[j];
        for (int j = 32; j < 64; j++) sum2 += xf[j];
        feat[15] = sum1 / 32.0f - sum2 / 32.0f;

        /* normalize */
        for (int f = 0; f < 16; f++) znorm[f] = (feat[f] - mean[f]) / std[f];

        /* logistic regression: score = znorm @ W + b */
        for (int c = 0; c < 2; c++) {
            float acc = b[c];
            for (int f = 0; f < 16; f++) acc += znorm[f] * W[f * 2 + c];
            score[c] = acc;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```