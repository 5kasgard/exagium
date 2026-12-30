```hypothesis
Family: featlog (hand-crafted temporal features + logistic regression).
Why: The anomalies are spikes (large 1st/2nd differences), level shifts (half-window mean/std change), and frequency changes (zero-crossing rate, autocorrelation). 16 features capture these efficiently; logistic regression on them is far cheaper than per-byte tables (16 vs 16k params) and more expressive for temporal patterns. If dev accuracy ≤ label-linear (0.9695) or instructions/item > 5000, the approach fails.
```

```python
"""featlog: hand-crafted temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (16): mean, std, range, max|dev|, diff1 mean/std/max/min/mean|diff1|, diff2 mean/std,
zero-cross rate, autocorr lag1/lag2, half-window mean diff, half-window std diff.
Exports: magic 0x414E4F4D, F=16, C=2, float32 mean[F], inv_std[F], weight[F*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, C = 16, 2
MAGIC = 0x414E4F4D  # "ANOM"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)  # 0..255
    feats = np.zeros((n, F), dtype=np.float32)

    # 0: mean, 1: std, 2: range, 3: max abs deviation from mean
    feats[:, 0] = Xf.mean(axis=1)
    feats[:, 1] = Xf.std(axis=1)
    feats[:, 2] = Xf.max(axis=1) - Xf.min(axis=1)
    feats[:, 3] = np.abs(Xf - feats[:, 0:1]).max(axis=1)

    # First differences (63)
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats[:, 4] = diff1.mean(axis=1)
    feats[:, 5] = diff1.std(axis=1)
    feats[:, 6] = diff1.max(axis=1)
    feats[:, 7] = diff1.min(axis=1)
    feats[:, 8] = np.abs(diff1).mean(axis=1)

    # Second differences (62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats[:, 9] = diff2.mean(axis=1)
    feats[:, 10] = diff2.std(axis=1)

    # 11: zero-crossing rate of diff1
    signs = np.sign(diff1)
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 11] = zc / 62.0

    # 12: autocorr lag 1 (unnormalized)
    feats[:, 12] = (Xf[:, :-1] * Xf[:, 1:]).mean(axis=1)
    # 13: autocorr lag 2
    feats[:, 13] = (Xf[:, :-2] * Xf[:, 2:]).mean(axis=1)

    # 14: half-window mean diff, 15: half-window std diff
    feats[:, 14] = Xf[:, :32].mean(axis=1) - Xf[:, 32:].mean(axis=1)
    feats[:, 15] = Xf[:, :32].std(axis=1) - Xf[:, 32:].std(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X)  # (n, F)
    n = Z.shape[0]

    # Feature normalization (mean, inv_std)
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    f_inv_std = (1.0 / f_std).astype(np.float32)
    Z = (Z - f_mean) * f_inv_std

    rng = np.random.default_rng(SEED)
    # Logistic regression: weight[F, C], bias[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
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
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, F, C, mean[F], inv_std[F], weight[F*C] (row-major), bias[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major: F*C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: int32 magic(0x414E4F4D), F=16, C=2; float32 mean[F], inv_std[F], W[F*C], b[C]. */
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
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad F/C\n"); return 3; }
    long expected = 12L + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *inv_std = mean + F;
    const float *W = inv_std + F;      // row-major [F*C]
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float once
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean, 1: std, 2: range, 3: max|dev|
        float sum = 0.0f, sum2 = 0.0f, xmin = 255.0f, xmax = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < xmin) xmin = v; if (v > xmax) xmax = v;
        }
        float mean_x = sum / 64.0f;
        float std_x = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean_x * mean_x));
        feat[0] = mean_x;
        feat[1] = std_x;
        feat[2] = xmax - xmin;
        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(xf[j] - mean_x);
            if (d > max_dev) max_dev = d;
        }
        feat[3] = max_dev;

        // First differences
        float diff1[63];
        float sum_d1 = 0.0f, sum2_d1 = 0.0f, max_d1 = -1e9f, min_d1 = 1e9f, sum_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j + 1] - xf[j];
            diff1[j] = d;
            sum_d1 += d; sum2_d1 += d * d;
            if (d > max_d1) max_d1 = d; if (d < min_d1) min_d1 = d;
            sum_abs_d1 += fabsf(d);
        }
        feat[4] = sum_d1 / 63.0f;
        feat[5] = sqrtf(fmaxf(0.0f, sum2_d1 / 63.0f - feat[4] * feat[4]));
        feat[6] = max_d1; feat[7] = min_d1; feat[8] = sum_abs_d1 / 63.0f;

        // Second differences
        float sum_d2 = 0.0f, sum2_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j + 1] - diff1[j];
            sum_d2 += d; sum2_d2 += d * d;
        }
        feat[9] = sum_d2 / 62.0f;
        feat[10] = sqrtf(fmaxf(0.0f, sum2_d2 / 62.0f - feat[9] * feat[9]));

        // 11: zero-crossing rate of diff1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            float a = diff1[j], b = diff1[j + 1];
            if ((a > 0 && b < 0) || (a < 0 && b > 0)) zc++;
        }
        feat[11] = (float)zc / 62.0f;

        // 12: autocorr lag1, 13: lag2 (unnormalized)
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += xf[j] * xf[j + 1];
        for (int j = 0; j < 62; j++) ac2 += xf[j] * xf[j + 2];
        feat[12] = ac1 / 63.0f; feat[13] = ac2 / 62.0f;

        // 14: half-window mean diff, 15: half-window std diff
        float sum_h1 = 0.0f, sum2_h1 = 0.0f, sum_h2 = 0.0f, sum2_h2 = 0.0f;
        for (int j = 0; j < 32; j++) { sum_h1 += xf[j]; sum2_h1 += xf[j] * xf[j]; }
        for (int j = 32; j < 64; j++) { sum_h2 += xf[j]; sum2_h2 += xf[j] * xf[j]; }
        float m1 = sum_h1 / 32.0f, m2 = sum_h2 / 32.0f;
        float s1 = sqrtf(fmaxf(0.0f, sum2_h1 / 32.0f - m1 * m1));
        float s2 = sqrtf(fmaxf(0.0f, sum2_h2 / 32.0f - m2 * m2));
        feat[14] = m1 - m2; feat[15] = s1 - s2;

        // Normalize features
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - mean[f]) * inv_std[f];

        // Linear scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float v = feat[f];
            score[0] += v * W[f * C + 0];
            score[1] += v * W[f * C + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```