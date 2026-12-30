```hypothesis
Family: tsfeat-logistic. Compute 10 hand-crafted time-series features (mean, std, max |diff1|, max |diff2|, mean |diff2|, zero-crossing rate, autocorr lags 1-3, range) on dequantized windows, standardize per feature using training statistics, then logistic regression. Captures spikes (max |diff2|), level shifts (max |diff1|, autocorr decay), frequency changes (zcr, autocorr) with ~1k ops/item. Fails if anomalies don't manifest in these statistics or if per-window normalization is essential.
```
```python
"""tsfeat-logistic: 10 time-series features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features on dequantized window (x = byte*8/255 - 4):
 0 mean, 1 std, 2 max|diff1|, 3 max|diff2|, 4 mean|diff2|,
 5 zero-crossing rate, 6 autocorr1, 7 autocorr2, 8 autocorr3, 9 range.
Per-feature z-scoring over train set. Adam lr=3e-3 L2=1e-4 batch=64 epochs=min(100,ceil(600000/n)).
Weights: magic 'TSFL', n_feat=10, n_class=2, feat_mean[10], feat_std[10], W[10][2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # 'TSFL'
N_FEAT, N_CLASS = 10, 2
SCALE, OFFSET = 8.0 / 255.0, -4.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(recs, n_bytes):
    """recs: list of bytes length n_bytes -> float32 (n, n_bytes)"""
    n = len(recs)
    arr = np.empty((n, n_bytes), dtype=np.float32)
    for i, r in enumerate(recs):
        arr[i] = np.frombuffer(r, dtype=np.uint8).astype(np.float32) * SCALE + OFFSET
    return arr


def compute_features(X):
    """X: (n, 64) float32 -> (n, 10) float32"""
    n = X.shape[0]
    F = np.empty((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = X[i]
        # 0: mean
        mu = x.mean()
        # 1: std
        sd = x.std()
        if sd < 1e-6:
            sd = 1e-6
        # diffs
        d1 = x[1:] - x[:-1]          # 63
        d2 = x[2:] - 2*x[1:-1] + x[:-2]  # 62
        ad1 = np.abs(d1)
        ad2 = np.abs(d2)
        # 2: max|diff1|
        f2 = ad1.max()
        # 3: max|diff2|
        f3 = ad2.max()
        # 4: mean|diff2|
        f4 = ad2.mean()
        # 5: zero-crossing rate of x
        f5 = ((x[:-1] * x[1:]) <= 0).mean()
        # 6,7,8: autocorr lags 1,2,3
        x2 = (x * x).sum()
        if x2 == 0:
            f6 = f7 = f8 = 0.0
        else:
            f6 = (x[:-1] * x[1:]).sum() / x2
            f7 = (x[:-2] * x[2:]).sum() / x2
            f8 = (x[:-3] * x[3:]).sum() / x2
        # 9: range
        f9 = x.max() - x.min()
        F[i] = [mu, sd, f2, f3, f4, f5, f6, f7, f8, f9]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = len(X_bytes)
    # Dequantize and compute raw features
    X_f = dequantize(X_bytes, 64)
    F_raw = compute_features(X_f)
    # Per-feature z-scoring on train set
    feat_mean = F_raw.mean(axis=0).astype(np.float32)
    feat_std = F_raw.std(axis=0).astype(np.float32)
    feat_std[feat_std < 1e-6] = 1e-6
    Z = ((F_raw - feat_mean) / feat_std).astype(np.float32)
    # Logistic regression (linear + softmax)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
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
    # Write weights.bin
    # magic(4), n_feat(4), n_class(4), _pad(4), feat_mean[10], feat_std[10], W[10][2], b[2]
    hdr = struct.pack("<4i", MAGIC, N_FEAT, N_CLASS, 0)
    body = (feat_mean.astype("<f4").tobytes() +
            feat_std.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat-logistic inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights format: magic 'TSFL'(0x5453464C), n_feat=10, n_class=2, pad,
 *   feat_mean[10], feat_std[10], W[10][2], b[2] (all float32 LE). */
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
    if (nw < 20 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 10 || n_class != 2) { fprintf(stderr, "bad dims %d %d\n", n_feat, n_class); return 3; }
    long expected = 20L + (long)n_feat * 2 * 4 + (long)n_feat * 2 * 4 + (long)n_class * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 5);
    const float *feat_std  = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[10], scores[2];
    const float SCALE = 8.0f / 255.0f, OFFSET = -4.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Dequantize to float x[64]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] * SCALE + OFFSET;
        // Feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        // Feature 1: std
        float sum2 = 0.0f;
        for (int j = 0; j < 64; j++) sum2 += xf[j] * xf[j];
        float var = sum2 / 64.0f - mean * mean;
        float std = var > 0.0f ? sqrtf(var) : 1e-6f;
        // Diff1 and diff2
        float max_ad1 = 0.0f, max_ad2 = 0.0f, sum_ad2 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d1 = fabsf(xf[j+1] - xf[j]);
            if (d1 > max_ad1) max_ad1 = d1;
        }
        for (int j = 0; j < 62; j++) {
            float d2 = fabsf(xf[j+2] - 2.0f*xf[j+1] + xf[j]);
            if (d2 > max_ad2) max_ad2 = d2;
            sum_ad2 += d2;
        }
        float mean_ad2 = sum_ad2 / 62.0f;
        // Feature 5: zero-crossing rate of x
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xf[j] * xf[j+1] <= 0.0f) zc++;
        float zcr = zc / 63.0f;
        // Features 6,7,8: autocorr lags 1,2,3
        float ac_den = sum2;
        float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
        if (ac_den > 0.0f) {
            float n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
            for (int j = 0; j < 63; j++) n1 += xf[j] * xf[j+1];
            for (int j = 0; j < 62; j++) n2 += xf[j] * xf[j+2];
            for (int j = 0; j < 61; j++) n3 += xf[j] * xf[j+3];
            ac1 = n1 / ac_den; ac2 = n2 / ac_den; ac3 = n3 / ac_den;
        }
        // Feature 9: range
        float minv = xf[0], maxv = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < minv) minv = xf[j]; if (xf[j] > maxv) maxv = xf[j]; }
        float range = maxv - minv;

        // Assemble raw features
        f[0] = mean; f[1] = std; f[2] = max_ad1; f[3] = max_ad2; f[4] = mean_ad2;
        f[5] = zcr; f[6] = ac1; f[7] = ac2; f[8] = ac3; f[9] = range;
        // Standardize and classify
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < 10; j++) {
            float z = (f[j] - feat_mean[j]) / feat_std[j];
            scores[0] += z * W[j * 2 + 0];
            scores[1] += z * W[j * 2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```