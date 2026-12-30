```hypothesis
Family: label-anodet (anomaly detector with hand-crafted features).
Why: The anomalies are spikes, level shifts, and frequency changes in 64-sample sinusoids. A small set of statistical features (mean, std, differences, autocorrelations) captures these patterns efficiently. A linear model on 16 features is extremely fast (few hundred instructions) and should beat label-linear's per-position lookup tables by modeling temporal structure.
Failure sign: If dev accuracy stays below 0.98 or instructions exceed 5000/item, the feature set is insufficient or too costly.
```

```python
"""label-anodet: hand-crafted features + logistic regression for anomaly windows.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FEATS = 16
MAGIC = 0x414E4F44  # "ANOD"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: float32[64]
    f = np.zeros(NUM_FEATS, dtype=np.float32)
    f[0] = x.mean()
    f[1] = x.std()
    f[2] = x.max()
    f[3] = x.min()
    d1 = x[1:] - x[:-1]                 # 63
    ad1 = np.abs(d1)
    f[4] = ad1.mean()
    f[5] = ad1.max()
    d2 = x[2:] - 2*x[1:-1] + x[:-2]     # 62
    ad2 = np.abs(d2)
    f[6] = ad2.mean()
    f[7] = ad2.max()
    # peaks
    peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
    f[8] = peaks
    # zero crossings of d1
    zc = ((d1[:-1] * d1[1:]) < 0).sum()
    f[9] = zc
    # autocorrelations
    xc = x - f[0]
    var = (xc * xc).sum()
    if var > 0:
        for lag, idx in [(1,10), (2,11), (3,12)]:
            f[idx] = (xc[:-lag] * xc[lag:]).sum() / var
    else:
        f[10] = f[11] = f[12] = 0.0
    f[13] = (d1 * d1).sum()
    f[14] = (d2 * d2).sum()
    f[15] = (x * x).mean()
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # per-position z-score statistics
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    # normalize and compute features
    X_norm = ((X_bytes.astype(np.float32) - mu) / sd).astype(np.float32)
    F = np.stack([compute_features(X_norm[i]) for i in range(n)], axis=0)  # (n, 16)

    rng = np.random.default_rng(SEED)
    # logistic regression weights: W[C, 16], b[C]
    W = (rng.uniform(-1, 1, (C, NUM_FEATS)) * math.sqrt(6.0 / NUM_FEATS)).astype(np.float32)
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
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f_batch, yy = F[idx], y[idx]
            logits = f_batch @ W.T + b
            g = softmax_grad(logits, yy)
            grad_W = g.T @ f_batch + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    out = struct.pack("<4i", MAGIC, d, NUM_FEATS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anodet infer.c: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F44) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + (long)d * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W  = sd + d;          // [C][F]
    const float *b  = W  + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64], feat[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - mu[j]) / sd[j];

        // features
        float mean = 0.0f;
        for (int j = 0; j < d; j++) mean += xf[j];
        mean /= d;
        feat[0] = mean;

        float var = 0.0f;
        float mx = xf[0], mn = xf[0];
        for (int j = 0; j < d; j++) {
            float v = xf[j] - mean;
            var += v * v;
            if (xf[j] > mx) mx = xf[j];
            if (xf[j] < mn) mn = xf[j];
        }
        var /= d;
        float std = sqrtf(var);
        feat[1] = std;
        feat[2] = mx;
        feat[3] = mn;

        float d1[63], ad1_sum = 0.0f, ad1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            float a = fabsf(d1[j]);
            ad1_sum += a;
            if (a > ad1_max) ad1_max = a;
        }
        feat[4] = ad1_sum / 63.0f;
        feat[5] = ad1_max;

        float d2[62], ad2_sum = 0.0f, ad2_max = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = xf[j+2] - 2.0f * xf[j+1] + xf[j];
            float a = fabsf(d2[j]);
            ad2_sum += a;
            if (a > ad2_max) ad2_max = a;
        }
        feat[6] = ad2_sum / 62.0f;
        feat[7] = ad2_max;

        int peaks = 0;
        for (int j = 1; j < 63; j++)
            if (xf[j] > xf[j-1] && xf[j] > xf[j+1]) peaks++;
        feat[8] = (float)peaks;

        int zc = 0;
        for (int j = 0; j < 62; j++)
            if (d1[j] * d1[j+1] < 0.0f) zc++;
        feat[9] = (float)zc;

        if (var > 0.0f) {
            float xc[64];
            for (int j = 0; j < d; j++) xc[j] = xf[j] - mean;
            for (int lag = 1; lag <= 3; lag++) {
                float sum = 0.0f;
                for (int j = 0; j < d - lag; j++) sum += xc[j] * xc[j+lag];
                feat[9 + lag] = sum / (var * d);
            }
        } else {
            feat[10] = feat[11] = feat[12] = 0.0f;
        }

        float e1 = 0.0f, e2 = 0.0f, sq_sum = 0.0f;
        for (int j = 0; j < 63; j++) e1 += d1[j] * d1[j];
        for (int j = 0; j < 62; j++) e2 += d2[j] * d2[j];
        for (int j = 0; j < d; j++) sq_sum += xf[j] * xf[j];
        feat[13] = e1;
        feat[14] = e2;
        feat[15] = sq_sum / d;

        // logits
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) sum += W[(long)c * F + f] * feat[f];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```