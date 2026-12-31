```hypothesis
Family: label-anofeat (anomaly feature extraction + logistic regression). Hand-crafted time/frequency features (stats, differences, zero-crossings, autocorrelation, energy ratios, spike counts, moments) capture the three anomaly types (spike, level shift, frequency change) better than raw bytes. A linear model on 20 features is extremely fast at inference. Failure: if features miss subtle anomalies or quantisation destroys signal, accuracy stays near label-linear (0.9695).
```
```python
import json, struct, sys

import numpy as np

SEED = 1
N_FEATURES = 20
LR = 0.1
EPOCHS = 1000
L2 = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 20) float32 features"""
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)

    mean = Xf.mean(axis=1)
    std = Xf.std(axis=1) + 1e-6
    feats[:, 0] = mean
    feats[:, 1] = std
    feats[:, 2] = Xf.max(axis=1) - Xf.min(axis=1)

    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats[:, 3] = np.abs(diff1).mean(axis=1)
    feats[:, 4] = diff1.std(axis=1)
    feats[:, 5] = diff1.max(axis=1)
    feats[:, 6] = diff1.min(axis=1)
    feats[:, 7] = np.abs(diff1).max(axis=1)

    diff2 = Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2]
    feats[:, 8] = np.abs(diff2).mean(axis=1)
    feats[:, 9] = np.abs(diff2).max(axis=1)

    centered = Xf - mean[:, None]
    signs = np.sign(centered)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 10] = zero_cross.astype(np.float32)

    var = std * std
    ac1 = (centered[:, :-1] * centered[:, 1:]).sum(axis=1) / (var * 63)
    ac2 = (centered[:, :-2] * centered[:, 2:]).sum(axis=1) / (var * 62)
    feats[:, 11] = ac1
    feats[:, 12] = ac2

    energy_first = (Xf[:, :32] ** 2).sum(axis=1)
    energy_second = (Xf[:, 32:] ** 2).sum(axis=1)
    feats[:, 13] = energy_first
    feats[:, 14] = energy_second
    feats[:, 15] = energy_first / (energy_second + 1e-6)

    z_scores = np.abs(centered) / std[:, None]
    feats[:, 16] = (z_scores > 3).sum(axis=1).astype(np.float32)
    feats[:, 17] = z_scores.max(axis=1)

    z3 = z_scores ** 3
    feats[:, 18] = z3.mean(axis=1)
    z4 = z_scores ** 4
    feats[:, 19] = z4.mean(axis=1) - 3

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    X_feat = extract_features(X_bytes)
    n, d = X_feat.shape
    assert d == N_FEATURES

    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0) + 1e-6
    X_std = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    w = rng.uniform(-0.01, 0.01, size=d).astype(np.float32)
    b = np.float32(0.0)

    for _ in range(EPOCHS):
        logits = X_std @ w + b
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = p - y
        dw = (X_std.T @ grad) / n + L2 * w
        db = grad.mean()
        w -= LR * dw
        b -= LR * db

    magic = 0x414E4F46
    out = struct.pack("<3i", magic, d, 2)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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

#define N_FEATURES 20
#define WINDOW_SIZE 64

static void extract_features(const unsigned char *x, float *feat) {
    float xf[WINDOW_SIZE];
    for (int i = 0; i < WINDOW_SIZE; i++) xf[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) mean += xf[i];
    mean /= WINDOW_SIZE;

    float var = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    var /= WINDOW_SIZE;
    float std = sqrtf(var) + 1e-6f;

    float min_val = xf[0], max_val = xf[0];
    for (int i = 1; i < WINDOW_SIZE; i++) {
        if (xf[i] < min_val) min_val = xf[i];
        if (xf[i] > max_val) max_val = xf[i];
    }
    feat[0] = mean;
    feat[1] = std;
    feat[2] = max_val - min_val;

    float sum_abs_diff1 = 0.0f, sum_diff1 = 0.0f, sum_sq_diff1 = 0.0f;
    float max_diff1 = -1e9f, min_diff1 = 1e9f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < WINDOW_SIZE - 1; i++) {
        float d = xf[i+1] - xf[i];
        sum_diff1 += d;
        sum_abs_diff1 += fabsf(d);
        sum_sq_diff1 += d * d;
        if (d > max_diff1) max_diff1 = d;
        if (d < min_diff1) min_diff1 = d;
        float ad = fabsf(d);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    float mean_diff1 = sum_diff1 / (WINDOW_SIZE - 1);
    feat[3] = sum_abs_diff1 / (WINDOW_SIZE - 1);
    feat[4] = sqrtf(sum_sq_diff1 / (WINDOW_SIZE - 1) - mean_diff1 * mean_diff1);
    feat[5] = max_diff1;
    feat[6] = min_diff1;
    feat[7] = max_abs_diff1;

    float sum_abs_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < WINDOW_SIZE - 2; i++) {
        float d = xf[i+2] - 2*xf[i+1] + xf[i];
        float ad = fabsf(d);
        sum_abs_diff2 += ad;
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    feat[8] = sum_abs_diff2 / (WINDOW_SIZE - 2);
    feat[9] = max_abs_diff2;

    int zero_cross = 0;
    float prev_sign = (xf[0] > mean) ? 1.0f : -1.0f;
    for (int i = 1; i < WINDOW_SIZE; i++) {
        float sign = (xf[i] > mean) ? 1.0f : -1.0f;
        if (sign * prev_sign < 0) zero_cross++;
        prev_sign = sign;
    }
    feat[10] = (float)zero_cross;

    float ac_num1 = 0.0f, ac_num2 = 0.0f;
    for (int i = 0; i < WINDOW_SIZE - 1; i++) ac_num1 += (xf[i] - mean) * (xf[i+1] - mean);
    for (int i = 0; i < WINDOW_SIZE - 2; i++) ac_num2 += (xf[i] - mean) * (xf[i+2] - mean);
    feat[11] = ac_num1 / (var * (WINDOW_SIZE - 1) + 1e-6f);
    feat[12] = ac_num2 / (var * (WINDOW_SIZE - 2) + 1e-6f);

    float energy_first = 0.0f, energy_second = 0.0f;
    for (int i = 0; i < 32; i++) energy_first += xf[i] * xf[i];
    for (int i = 32; i < 64; i++) energy_second += xf[i] * xf[i];
    feat[13] = energy_first;
    feat[14] = energy_second;
    feat[15] = energy_first / (energy_second + 1e-6f);

    int spike_count = 0;
    float max_z = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
        float z = fabsf(xf[i] - mean) / std;
        if (z > 3.0f) spike_count++;
        if (z > max_z) max_z = z;
    }
    feat[16] = (float)spike_count;
    feat[17] = max_z;

    float sum_z3 = 0.0f, sum_z4 = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
        float z = (xf[i] - mean) / std;
        float z2 = z * z;
        sum_z3 += z2 * z;
        sum_z4 += z2 * z2;
    }
    feat[18] = sum_z3 / WINDOW_SIZE;
    feat[19] = sum_z4 / WINDOW_SIZE - 3.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != N_FEATURES || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int expected_size = 12 + 4 * d * 2 + 4 * d + 4;
    if (nw != expected_size) { fprintf(stderr, "bad weights size %d != %d\n", nw, expected_size); return 3; }

    float *feat_mean = (float *)(hd + 3);
    float *feat_std = feat_mean + d;
    float *weights = feat_std + d;
    float bias = weights[d];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEATURES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != WINDOW_SIZE) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WINDOW_SIZE); return 3; }

        extract_features(xi, feat);

        for (int j = 0; j < d; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        float logit = bias;
        for (int j = 0; j < d; j++) logit += feat[j] * weights[j];
        float p1 = 1.0f / (1.0f + expf(-logit));

        unsigned char best = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```