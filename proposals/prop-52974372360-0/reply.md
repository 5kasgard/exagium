```hypothesis
Family: featlog (temporal feature + logistic regression). The anomaly types (spike, level shift, frequency change) create strong signatures in simple temporal statistics: mean, variance, first/second difference extremes, zero-crossing rate, and short-lag autocorrelations. A tiny hand-crafted feature vector (12 dims) followed by a regularized linear classifier should capture these signatures with far fewer operations than a per-byte linear model, while matching or beating its accuracy. If dev accuracy falls below 0.975 or inference cost exceeds 5k instructions/item, the approach fails.
```
```python
"""featlog: temporal feature extraction + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (12): mean, std, max, min, mean|diff1|, max|diff1|, mean|diff2|, max|diff2|,
               zero-crossing rate (de-meaned), autocorr lag1, lag2, lag3.
Dequantize: x = (byte/255)*8 - 4. Normalize features (mean/std on train).
Logistic regression with Adam (lr=0.01, L2=1e-4, batch=64, epochs=100).
Weights file: magic 0x464C4F47, nfeat=12, float32[12] feat_mean, feat_std, float32[12] w, float32 b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 100
MAGIC = 0x464C4F47  # 'FLOG'
NFEAT = 12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # bytes_arr: (n, 64) uint8 -> (n, 64) float32
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(x):
    # x: (n, 64) float32
    n = x.shape[0]
    feats = np.zeros((n, NFEAT), dtype=np.float32)
    # mean, std, max, min
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1) + 1e-6
    feats[:, 2] = x.max(axis=1)
    feats[:, 3] = x.min(axis=1)
    # first diff
    d1 = np.diff(x, axis=1)
    ad1 = np.abs(d1)
    feats[:, 4] = ad1.mean(axis=1)
    feats[:, 5] = ad1.max(axis=1)
    # second diff
    d2 = np.diff(d1, axis=1)
    ad2 = np.abs(d2)
    feats[:, 6] = ad2.mean(axis=1)
    feats[:, 7] = ad2.max(axis=1)
    # zero-crossing rate on de-meaned
    x_dm = x - x.mean(axis=1, keepdims=True)
    zc = ((x_dm[:, :-1] * x_dm[:, 1:]) < 0).sum(axis=1).astype(np.float32) / 63.0
    feats[:, 8] = zc
    # autocorr lag 1,2,3
    for lag, col in [(1, 9), (2, 10), (3, 11)]:
        num = (x_dm[:, :-lag] * x_dm[:, lag:]).sum(axis=1)
        den = (x_dm * x_dm).sum(axis=1) + 1e-6
        feats[:, col] = num / den
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    X = dequantize(X_bytes)
    F = compute_features(X)

    # normalize features on train
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-6
    Z = (F - f_mean) / f_std  # (n, 12)

    n, d = Z.shape
    rng = np.random.default_rng(SEED)
    w = (rng.uniform(-1, 1, d) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.float32(0.0)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid_grad(logits, yy):
        # logits: (batch,), yy: (batch,)
        p = 1.0 / (1.0 + np.exp(-logits))
        g = p - yy
        return g.astype(np.float32)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ w + b
            g = sigmoid_grad(logits, yy)  # (batch,)
            grad_w = (z.T @ g) / len(yy) + L2 * w
            grad_b = g.mean()
            grads = [grad_w, np.float32(grad_b)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    out = struct.pack("<3i", MAGIC, NFEAT, 0)  # third int reserved
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* featlog infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights file: magic 0x464C4F47, nfeat=12, reserved, float32[12] feat_mean, feat_std, w[12], bias.
 * Features computed in float32, same formulas as train.py. */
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
    if (nw < 16 || hd[0] != 0x464C4F47 || hd[1] != 12) { fprintf(stderr, "bad weights\n"); return 3; }
    const int NFEAT = 12;
    long expected = 12 + 4L * (NFEAT * 3 + 1);  // 3 int32 + 3*NFEAT float32 + 1 float32
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + NFEAT;
    const float *w         = feat_std  + NFEAT;
    const float *bias      = w         + NFEAT;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64], xdm[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
            sum += xf[j];
        }
        float mean = sum / 64.0f;
        // de-mean and compute variance
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            xdm[j] = xf[j] - mean;
            var += xdm[j] * xdm[j];
        }
        var /= 64.0f;
        float std = sqrtf(var) + 1e-6f;
        float maxv = xf[0], minv = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > maxv) maxv = xf[j];
            if (xf[j] < minv) minv = xf[j];
        }
        // first diff
        float d1[63], ad1_sum = 0.0f, ad1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            float a = fabsf(d1[j]);
            ad1_sum += a;
            if (a > ad1_max) ad1_max = a;
        }
        // second diff
        float d2[62], ad2_sum = 0.0f, ad2_max = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            float a = fabsf(d2[j]);
            ad2_sum += a;
            if (a > ad2_max) ad2_max = a;
        }
        // zero-crossing rate on de-meaned
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xdm[j] * xdm[j+1] < 0.0f) zc++;
        float zcr = zc / 63.0f;
        // autocorr lag 1,2,3
        float ac[3] = {0};
        for (int lag = 1; lag <= 3; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xdm[j] * xdm[j+lag];
            ac[lag-1] = num / (var * 64.0f + 1e-6f);
        }
        // assemble feature vector
        float f[12] = {
            mean, std, maxv, minv,
            ad1_sum / 63.0f, ad1_max,
            ad2_sum / 62.0f, ad2_max,
            zcr,
            ac[0], ac[1], ac[2]
        };
        // normalize and compute logit
        float logit = *bias;
        for (int j = 0; j < NFEAT; j++) {
            float zn = (f[j] - feat_mean[j]) / feat_std[j];
            logit += zn * w[j];
        }
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```