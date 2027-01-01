```hypothesis
Family: tsfeat (time-series feature logistic regression). The anomaly task injects spikes, level shifts, and frequency changes into noisy sinusoids. Hand-crafted features (mean, std, differences, autocorrelation, DFT magnitudes, zero-crossings) directly target these distortions and are cheap to compute. A logistic regression on ~24 features should exceed label-linear's 0.9695 by capturing temporal structure that per-byte tables miss, at similar inference cost. Failure: dev accuracy ≤ 0.970.
```
```python
"""tsfeat: time-series feature extraction + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (24): mean, std, min, max, diff_mean, diff_std, diff_max_abs,
diff2_mean, diff2_std, diff2_max_abs, acf[1..8], dft_mag[1..4], zcr, ptp.
Deterministic Adam, fixed seed, single thread."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # 'TSFL'
N_FEAT = 24
C = 2
EPS = 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)

    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    feats[:, 4] = d1.mean(axis=1)
    feats[:, 5] = d1.std(axis=1)
    feats[:, 6] = np.abs(d1).max(axis=1)

    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    feats[:, 7] = d2.mean(axis=1)
    feats[:, 8] = d2.std(axis=1)
    feats[:, 9] = np.abs(d2).max(axis=1)

    # autocorrelation lags 1..8
    xc = x - feats[:, 0:1]
    denom = (xc * xc).sum(axis=1) + EPS
    for k in range(1, 9):
        num = (xc[:, :-k] * xc[:, k:]).sum(axis=1)
        feats[:, 9 + k] = num / denom

    # DFT magnitudes at bins 1..4 (64-point)
    n_fft = 64
    for b in range(1, 5):
        ang = 2.0 * math.pi * b * np.arange(n_fft) / n_fft
        cos_t = np.cos(ang, dtype=np.float32)
        sin_t = np.sin(ang, dtype=np.float32)
        re = (x * cos_t).sum(axis=1)
        im = -(x * sin_t).sum(axis=1)
        feats[:, 17 + b] = np.sqrt(re * re + im * im)

    # zero-crossing rate of de-meaned signal
    xz = xc
    zc = ((xz[:, :-1] * xz[:, 1:]) < 0).sum(axis=1)
    feats[:, 22] = zc / 63.0

    # peak-to-peak
    feats[:, 23] = feats[:, 3] - feats[:, 2]

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    Z = extract_features(X_bytes)

    # normalize features using training statistics
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std < EPS] = 1.0
    Z = (Z - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    # logistic regression: W[N_FEAT, C], b[C]
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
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
            G = (P / len(yy)).astype(np.float32)  # (B, C)
            grad_W = (z.T @ G + L2 * W).astype(np.float32)
            grad_b = G.sum(axis=0).astype(np.float32)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, n_feat, C, f_mean, f_std, W, b
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Extracts 24 time-series features, normalizes, applies logistic regression. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x5453464C) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 24 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * n_feat * 2 + 4L * n_feat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + n_feat;
    const float *W      = f_std + n_feat;           // [n_feat][C]
    const float *b      = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[24], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean, 1: std, 2: min, 3: max
        float sum = 0.0f, minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            sum += xf[j];
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        float mean = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f);
        feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

        // first differences
        float d1[63];
        float sum_d1 = 0.0f, max_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            sum_d1 += d1[j];
            float ad = fabsf(d1[j]); if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = 0.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var_d1 += d * d; }
        feat[4] = mean_d1;
        feat[5] = sqrtf(var_d1 / 63.0f);
        feat[6] = max_abs_d1;

        // second differences
        float d2[62];
        float sum_d2 = 0.0f, max_abs_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            sum_d2 += d2[j];
            float ad = fabsf(d2[j]); if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = 0.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mean_d2; var_d2 += d * d; }
        feat[7] = mean_d2;
        feat[8] = sqrtf(var_d2 / 62.0f);
        feat[9] = max_abs_d2;

        // autocorrelation lags 1..8
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        denom += 1e-6f;
        for (int lag = 1; lag <= 8; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j + lag];
            feat[9 + lag] = num / denom;
        }

        // DFT magnitudes at bins 1..4
        const float PI2 = 6.283185307179586f;
        for (int b = 1; b <= 4; b++) {
            float re = 0.0f, im = 0.0f;
            for (int j = 0; j < 64; j++) {
                float ang = PI2 * b * j / 64.0f;
                re += xf[j] * cosf(ang);
                im -= xf[j] * sinf(ang);
            }
            feat[17 + b] = sqrtf(re * re + im * im);
        }

        // zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j + 1] < 0.0f) zc++;
        feat[22] = zc / 63.0f;

        // peak-to-peak
        feat[23] = maxv - minv;

        // normalize
        for (int f = 0; f < 24; f++) {
            feat[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        // logistic regression
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 24; f++) {
            score[0] += feat[f] * W[f * 2 + 0];
            score[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```