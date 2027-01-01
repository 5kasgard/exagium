```hypothesis
Family: anomlp (anomaly MLP with engineered features). The three anomaly types (spike, level shift, frequency change) produce distinct signatures in time-series statistics: spikes → large 1st/2nd differences, level shifts → half-window mean/std divergence, frequency changes → autocorrelation & zero-crossing shifts. A 24-feature vector (moments, differences, autocorrelations, spectral ratios, half-window stats, peak counts) fed to a tiny 24→32→2 ReLU MLP captures these non-linear interactions more effectively than per-byte linear models, while inference stays ~3k ops/item. If dev accuracy ≤ 0.975 or instructions/item > 10k, the feature set is insufficient or too costly.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
HIDDEN = 32
FEATURE_DIM = 24


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    n = X_bytes.shape[0]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    feats = np.zeros((n, FEATURE_DIM), dtype=np.float32)

    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)

    dx = X[:, 1:] - X[:, :-1]
    feats[:, 4] = dx.mean(axis=1)
    feats[:, 5] = dx.std(axis=1)
    feats[:, 6] = np.abs(dx).max(axis=1)

    d2x = dx[:, 1:] - dx[:, :-1]
    feats[:, 7] = np.abs(d2x).max(axis=1)

    feats[:, 8] = ((dx[:, 1:] * dx[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 9] = ((X[:, 1:] * X[:, :-1]) < 0).sum(axis=1).astype(np.float32)

    for i, lag in enumerate([1, 2, 4, 8, 16]):
        x1 = X[:, :-lag]
        x2 = X[:, lag:]
        num = (x1 * x2).sum(axis=1)
        den = np.sqrt((x1 * x1).sum(axis=1) * (x2 * x2).sum(axis=1)) + 1e-8
        feats[:, 10 + i] = num / den

    feats[:, 15] = (X * X).sum(axis=1)
    feats[:, 16] = (dx * dx).sum(axis=1)
    feats[:, 17] = feats[:, 16] / (feats[:, 15] + 1e-8)

    feats[:, 18] = X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)
    feats[:, 19] = X[:, :32].std(axis=1) - X[:, 32:].std(axis=1)

    m3 = ((X - feats[:, 0:1]) ** 3).mean(axis=1)
    feats[:, 20] = m3 / (feats[:, 1] ** 3 + 1e-8)

    m4 = ((X - feats[:, 0:1]) ** 4).mean(axis=1)
    feats[:, 21] = m4 / (feats[:, 1] ** 4 + 1e-8) - 3.0

    feats[:, 22] = feats[:, 3] - feats[:, 2]

    peaks = (X[:, 1:-1] > X[:, :-2]) & (X[:, 1:-1] > X[:, 2:])
    feats[:, 23] = peaks.sum(axis=1).astype(np.float32)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    F = extract_features(X_bytes)
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (FEATURE_DIM, HIDDEN)) * math.sqrt(6.0 / FEATURE_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            g = softmax_grad(logits, yy)
            gh = g @ W2.T
            gh[h <= 0] = 0

            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    MAGIC = 0x4D4F4E41
    out = struct.pack("<4i", MAGIC, FEATURE_DIM, HIDDEN, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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

#define FEAT_DIM 24
#define HIDDEN 32
#define CLASSES 2

static void extract_features(const unsigned char *x_bytes, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (x_bytes[i] / 255.0f) * 8.0f - 4.0f;

    float sum = 0, sum2 = 0, xmin = x[0], xmax = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i]; sum2 += x[i] * x[i];
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = var > 0 ? sqrtf(var) : 1.0f;
    feats[0] = mean; feats[1] = std; feats[2] = xmin; feats[3] = xmax;

    float dx[63];
    for (int i = 0; i < 63; i++) dx[i] = x[i+1] - x[i];

    float sum_dx = 0, sum2_dx = 0, max_abs_dx = 0;
    for (int i = 0; i < 63; i++) {
        sum_dx += dx[i]; sum2_dx += dx[i] * dx[i];
        float adx = dx[i] >= 0 ? dx[i] : -dx[i];
        if (adx > max_abs_dx) max_abs_dx = adx;
    }
    feats[4] = sum_dx / 63.0f;
    float var_dx = sum2_dx / 63.0f - feats[4] * feats[4];
    feats[5] = var_dx > 0 ? sqrtf(var_dx) : 1.0f;
    feats[6] = max_abs_dx;

    float d2x[62], max_abs_d2x = 0;
    for (int i = 0; i < 62; i++) {
        d2x[i] = dx[i+1] - dx[i];
        float ad2x = d2x[i] >= 0 ? d2x[i] : -d2x[i];
        if (ad2x > max_abs_d2x) max_abs_d2x = ad2x;
    }
    feats[7] = max_abs_d2x;

    int zc_dx = 0;
    for (int i = 0; i < 62; i++) if (dx[i] * dx[i+1] < 0) zc_dx++;
    feats[8] = (float)zc_dx;

    int zc_x = 0;
    for (int i = 0; i < 63; i++) if (x[i] * x[i+1] < 0) zc_x++;
    feats[9] = (float)zc_x;

    int lags[5] = {1, 2, 4, 8, 16};
    for (int li = 0; li < 5; li++) {
        int lag = lags[li];
        float num = 0, den1 = 0, den2 = 0;
        for (int i = 0; i < 64 - lag; i++) {
            num += x[i] * x[i+lag];
            den1 += x[i] * x[i];
            den2 += x[i+lag] * x[i+lag];
        }
        feats[10 + li] = num / (sqrtf(den1 * den2) + 1e-8f);
    }

    feats[15] = sum2;
    feats[16] = sum2_dx;
    feats[17] = feats[16] / (feats[15] + 1e-8f);

    float sum_first = 0, sum_second = 0, sum2_first = 0, sum2_second = 0;
    for (int i = 0; i < 32; i++) { sum_first += x[i]; sum2_first += x[i]*x[i]; }
    for (int i = 32; i < 64; i++) { sum_second += x[i]; sum2_second += x[i]*x[i]; }
    feats[18] = sum_first/32.0f - sum_second/32.0f;
    float mean_first = sum_first/32.0f, mean_second = sum_second/32.0f;
    float var_first = sum2_first/32.0f - mean_first*mean_first;
    float var_second = sum2_second/32.0f - mean_second*mean_second;
    float std_first = var_first > 0 ? sqrtf(var_first) : 1.0f;
    float std_second = var_second > 0 ? sqrtf(var_second) : 1.0f;
    feats[19] = std_first - std_second;

    float m3 = 0;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; m3 += d * d * d; }
    feats[20] = (m3 / 64.0f) / (std * std * std + 1e-8f);

    float m4 = 0;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; m4 += d * d * d * d; }
    feats[21] = (m4 / 64.0f) / (std * std * std * std + 1e-8f) - 3.0f;

    feats[22] = xmax - xmin;

    int peaks = 0;
    for (int i = 1; i < 63; i++) if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;
    feats[23] = (float)peaks;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    if (nw < 16 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int feat_dim = hd[1], hidden = hd[2], C = hd[3];
    if (feat_dim != FEAT_DIM || hidden != HIDDEN || C != CLASSES) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * feat_dim * 2 + 4L * ((long)feat_dim * hidden + hidden + (long)hidden * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + feat_dim;
    const float *W1 = f_std + feat_dim;
    const float *b1 = W1 + (long)feat_dim * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[FEAT_DIM], z[FEAT_DIM], h[HIDDEN], logits[CLASSES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        extract_features(xi, feats);
        for (int j = 0; j < FEAT_DIM; j++) z[j] = (feats[j] - f_mean[j]) / f_std[j];

        for (int u = 0; u < HIDDEN; u++) {
            float sum = b1[u];
            for (int j = 0; j < FEAT_DIM; j++) sum += z[j] * W1[(long)j * HIDDEN + u];
            h[u] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < CLASSES; c++) {
            float sum = b2[c];
            for (int u = 0; u < HIDDEN; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < CLASSES; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```