```hypothesis
Family: label-tslinear (Time Series Linear). Extracts 32 hand-crafted temporal features per 64-sample window (moments, difference statistics, segment stats, autocorrelation numerators, energy) and trains a 2-class logistic regression. Anomalies are spikes (captured by max|diff1|), level shifts (segment mean differences), and frequency changes (autocorrelation peak shifts) — all invisible to per-byte linear models. Inference costs ~64 FMA/item. Failure: dev accuracy ≤ label-linear, meaning features don't separate the anomaly types.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, 32), dtype=np.float32)

    mu = x.mean(axis=1)
    sigma = x.std(axis=1) + 1e-8
    feats[:, 0] = mu
    feats[:, 1] = sigma
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)

    first32 = x[:, :32]
    last32 = x[:, 32:]
    feats[:, 4] = first32.mean(axis=1)
    feats[:, 5] = last32.mean(axis=1)
    feats[:, 6] = first32.std(axis=1)
    feats[:, 7] = last32.std(axis=1)

    diff1 = x[:, 1:] - x[:, :-1]
    feats[:, 8] = diff1.mean(axis=1)
    feats[:, 9] = diff1.std(axis=1)
    feats[:, 10] = diff1.max(axis=1)
    feats[:, 11] = diff1.min(axis=1)
    feats[:, 12] = np.abs(diff1).max(axis=1)

    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats[:, 13] = diff2.mean(axis=1)
    feats[:, 14] = diff2.std(axis=1)
    feats[:, 15] = diff2.max(axis=1)
    feats[:, 16] = diff2.min(axis=1)
    feats[:, 17] = np.abs(diff2).max(axis=1)

    for i, seg in enumerate([x[:, 0:16], x[:, 16:32], x[:, 32:48], x[:, 48:64]]):
        feats[:, 18 + i] = seg.mean(axis=1)
        feats[:, 22 + i] = seg.std(axis=1)

    xc = x - mu[:, None]
    for i, lag in enumerate([1, 2, 4, 8, 16]):
        feats[:, 26 + i] = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)

    feats[:, 31] = (x * x).sum(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X)
    n, k = Z.shape
    assert k == 32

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

            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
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

    out = struct.pack("<3i", 0x54534C31, k, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54534C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (C != 2 || k != 32 || nw != 12 + 4L * k * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[32], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += xf[j];
        mu /= 64.0f;

        float var = 0.0f, xmin = xf[0], xmax = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mu; var += d * d;
            if (xf[j] < xmin) xmin = xf[j];
            if (xf[j] > xmax) xmax = xf[j];
        }
        float sigma = sqrtf(var / 64.0f) + 1e-8f;

        feats[0] = mu; feats[1] = sigma; feats[2] = xmin; feats[3] = xmax;

        float mu_first = 0.0f, mu_last = 0.0f, var_first = 0.0f, var_last = 0.0f;
        for (int j = 0; j < 32; j++) { mu_first += xf[j]; mu_last += xf[32 + j]; }
        mu_first /= 32.0f; mu_last /= 32.0f;
        for (int j = 0; j < 32; j++) {
            float d = xf[j] - mu_first; var_first += d * d;
            d = xf[32 + j] - mu_last; var_last += d * d;
        }
        feats[4] = mu_first; feats[5] = mu_last;
        feats[6] = sqrtf(var_first / 32.0f); feats[7] = sqrtf(var_last / 32.0f);

        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = xf[j + 1] - xf[j];
        float mu_d1 = 0.0f, var_d1 = 0.0f;
        float max_d1 = diff1[0], min_d1 = diff1[0], maxabs_d1 = fabsf(diff1[0]);
        for (int j = 0; j < 63; j++) { mu_d1 += diff1[j];
            if (diff1[j] > max_d1) max_d1 = diff1[j];
            if (diff1[j] < min_d1) min_d1 = diff1[j];
            float ad = fabsf(diff1[j]); if (ad > maxabs_d1) maxabs_d1 = ad; }
        mu_d1 /= 63.0f;
        for (int j = 0; j < 63; j++) { float d = diff1[j] - mu_d1; var_d1 += d * d; }
        feats[8] = mu_d1; feats[9] = sqrtf(var_d1 / 63.0f);
        feats[10] = max_d1; feats[11] = min_d1; feats[12] = maxabs_d1;

        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j + 1] - diff1[j];
        float mu_d2 = 0.0f, var_d2 = 0.0f;
        float max_d2 = diff2[0], min_d2 = diff2[0], maxabs_d2 = fabsf(diff2[0]);
        for (int j = 0; j < 62; j++) { mu_d2 += diff2[j];
            if (diff2[j] > max_d2) max_d2 = diff2[j];
            if (diff2[j] < min_d2) min_d2 = diff2[j];
            float ad = fabsf(diff2[j]); if (ad > maxabs_d2) maxabs_d2 = ad; }
        mu_d2 /= 62.0f;
        for (int j = 0; j < 62; j++) { float d = diff2[j] - mu_d2; var_d2 += d * d; }
        feats[13] = mu_d2; feats[14] = sqrtf(var_d2 / 62.0f);
        feats[15] = max_d2; feats[16] = min_d2; feats[17] = maxabs_d2;

        for (int s = 0; s < 4; s++) {
            float seg_mu = 0.0f, seg_var = 0.0f;
            for (int j = 0; j < 16; j++) seg_mu += xf[s * 16 + j];
            seg_mu /= 16.0f;
            for (int j = 0; j < 16; j++) { float d = xf[s * 16 + j] - seg_mu; seg_var += d * d; }
            feats[18 + s] = seg_mu; feats[22 + s] = sqrtf(seg_var / 16.0f);
        }

        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mu;
        int lags[5] = {1, 2, 4, 8, 16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li]; float sum = 0.0f;
            for (int j = 0; j < 64 - lag; j++) sum += xc[j] * xc[j + lag];
            feats[26 + li] = sum;
        }

        float energy = 0.0f;
        for (int j = 0; j < 64; j++) energy += xf[j] * xf[j];
        feats[31] = energy;

        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < k; f++) {
            float v = feats[f];
            scores[0] += v * W[(long)f * C + 0];
            scores[1] += v * W[(long)f * C + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```