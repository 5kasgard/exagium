```hypothesis
The anomaly types (spike, level shift, frequency change) manifest as distinct patterns in temporal derivatives and autocorrelation of the 64-sample windows. A logistic regression on 16 handcrafted translation-invariant features (statistics of first/second differences, autocorrelations at multiple lags, zero-crossing rate, skew/kurtosis) will capture these patterns more efficiently than per-position byte histograms, yielding higher accuracy with drastically fewer parameters and lower inference cost.
```
```python
"""Anomaly detection via handcrafted temporal features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x4D4F4E41  # "ANOM" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x_bytes):
    """x_bytes: (N, 64) uint8 -> (N, 16) float64 features"""
    x = x_bytes.astype(np.float64)
    N = x.shape[0]
    feats = np.zeros((N, N_FEAT), dtype=np.float64)

    dx = x[:, 1:] - x[:, :-1]           # (N, 63)
    ddx = dx[:, 1:] - dx[:, :-1]        # (N, 62)

    # 0: mean(x), 1: std(x)
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)

    # 2: mean(dx), 3: std(dx), 4: max|dx|
    feats[:, 2] = dx.mean(axis=1)
    feats[:, 3] = dx.std(axis=1)
    feats[:, 4] = np.abs(dx).max(axis=1)

    # 5: mean(ddx), 6: std(ddx), 7: max|ddx|
    feats[:, 5] = ddx.mean(axis=1)
    feats[:, 6] = ddx.std(axis=1)
    feats[:, 7] = np.abs(ddx).max(axis=1)

    # autocorrelations of dx at lags 1,2,4,8,16 -> features 8..12
    dx_c = dx - dx.mean(axis=1, keepdims=True)
    dx_var = (dx_c ** 2).sum(axis=1) + 1e-12
    for idx, lag in enumerate([1, 2, 4, 8, 16]):
        if lag < dx.shape[1]:
            num = (dx_c[:, :-lag] * dx_c[:, lag:]).sum(axis=1)
            feats[:, 8 + idx] = num / dx_var
        else:
            feats[:, 8 + idx] = 0.0

    # 13: zero-crossing rate of dx
    zc = ((dx[:, :-1] * dx[:, 1:]) < 0).sum(axis=1)
    feats[:, 13] = zc / (dx.shape[1] - 1)

    # 14: skewness of dx, 15: excess kurtosis of dx
    dx_std = dx.std(axis=1) + 1e-12
    dx_z = (dx - dx.mean(axis=1, keepdims=True)) / dx_std[:, None]
    feats[:, 14] = (dx_z ** 3).mean(axis=1)
    feats[:, 15] = (dx_z ** 4).mean(axis=1) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Compute features
    Z = compute_features(X_bytes)  # (N, 16) float64
    n, d = Z.shape
    assert d == N_FEAT

    # Standardize features on training set
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std < 1e-8] = 1.0
    Z_norm = (Z - feat_mean) / feat_std  # float64

    # Logistic regression with Adam (float32 for training)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    Z32 = Z_norm.astype(np.float32)
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z32[idx], y[idx]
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, n_feat, C, feat_mean[16], feat_std[16], W[16*2], b[2] all float32 LE
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Anomaly feature-based logistic regression: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0 or 1). */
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
    if (nw < 12 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + (long)d * 4 * 2 + (long)d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + d;
    const float *W = feat_std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // First differences (63)
        float dx[63];
        for (int j = 0; j < 63; j++) dx[j] = xf[j+1] - xf[j];

        // Second differences (62)
        float ddx[62];
        for (int j = 0; j < 62; j++) ddx[j] = dx[j+1] - dx[j];

        // Features 0-1: mean, std of x
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) { sum += xf[j]; sum2 += xf[j]*xf[j]; }
        float mean_x = sum / 64.0f;
        float var_x = sum2 / 64.0f - mean_x*mean_x;
        feat[0] = mean_x;
        feat[1] = sqrtf(var_x > 0 ? var_x : 0.0f);

        // Features 2-4: mean, std, max|dx|
        sum = 0.0f; sum2 = 0.0f; float max_abs_dx = 0.0f;
        for (int j = 0; j < 63; j++) {
            sum += dx[j];
            sum2 += dx[j]*dx[j];
            float adx = fabsf(dx[j]);
            if (adx > max_abs_dx) max_abs_dx = adx;
        }
        float mean_dx = sum / 63.0f;
        float var_dx = sum2 / 63.0f - mean_dx*mean_dx;
        feat[2] = mean_dx;
        feat[3] = sqrtf(var_dx > 0 ? var_dx : 0.0f);
        feat[4] = max_abs_dx;

        // Features 5-7: mean, std, max|ddx|
        sum = 0.0f; sum2 = 0.0f; float max_abs_ddx = 0.0f;
        for (int j = 0; j < 62; j++) {
            sum += ddx[j];
            sum2 += ddx[j]*ddx[j];
            float addx = fabsf(ddx[j]);
            if (addx > max_abs_ddx) max_abs_ddx = addx;
        }
        float mean_ddx = sum / 62.0f;
        float var_ddx = sum2 / 62.0f - mean_ddx*mean_ddx;
        feat[5] = mean_ddx;
        feat[6] = sqrtf(var_ddx > 0 ? var_ddx : 0.0f);
        feat[7] = max_abs_ddx;

        // Features 8-12: autocorr of dx at lags 1,2,4,8,16
        float dx_c[63];
        for (int j = 0; j < 63; j++) dx_c[j] = dx[j] - mean_dx;
        float dx_var = 0.0f;
        for (int j = 0; j < 63; j++) dx_var += dx_c[j]*dx_c[j];
        dx_var += 1e-12f;
        int lags[5] = {1,2,4,8,16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            float num = 0.0f;
            if (lag < 63) {
                for (int j = 0; j < 63 - lag; j++) num += dx_c[j] * dx_c[j+lag];
            }
            feat[8+li] = num / dx_var;
        }

        // Feature 13: zero-crossing rate of dx
        int zc = 0;
        for (int j = 0; j < 62; j++) if (dx[j] * dx[j+1] < 0.0f) zc++;
        feat[13] = (float)zc / 62.0f;

        // Features 14-15: skewness and excess kurtosis of dx
        float std_dx = sqrtf(var_dx) + 1e-12f;
        float skew = 0.0f, kurt = 0.0f;
        for (int j = 0; j < 63; j++) {
            float z = dx_c[j] / std_dx;
            float z2 = z*z;
            skew += z * z2;
            kurt += z2 * z2;
        }
        feat[14] = skew / 63.0f;
        feat[15] = kurt / 63.0f - 3.0f;

        // Standardize and compute scores
        for (int c = 0; c < 2; c++) scores[c] = b[c];
        for (int f = 0; f < 16; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            scores[0] += z * W[f * 2 + 0];
            scores[1] += z * W[f * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```