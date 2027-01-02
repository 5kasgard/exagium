```hypothesis
The "label-stat" family uses a logistic regression on 10 handcrafted statistical features (mean, std, min, max, first/second difference extremes and means, zero‑crossing rate of first differences, skewness) extracted from each 64‑byte window. Anomalies (spikes, level shifts, frequency changes) directly perturb these statistics, so a linear model on them should capture the signal more efficiently than a per‑byte linear model. With only 10 features the model has ~20 parameters, yielding far lower inference cost. If the features are insufficient to separate the classes, dev accuracy will not exceed the linear baseline.
```

```python
"""label-stat: logistic regression on 10 statistical features of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # 'STAT'
F = 10  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_float(arr):
    # card: (x+4)/8*255 rounded and clipped to 0..255
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = bytes_to_float(X_bytes)
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = X[i]
        # 1 mean
        mu = x.mean()
        # 2 std
        sd = x.std()
        # 3 min
        mn = x.min()
        # 4 max
        mx = x.max()
        # first differences
        d1 = x[1:] - x[:-1]  # 63
        # 5 max abs first diff
        max_ad1 = np.abs(d1).max()
        # 6 mean abs first diff
        mean_ad1 = np.abs(d1).mean()
        # 7 zero crossings of first diff
        zc = ((d1[1:] * d1[:-1]) < 0).sum()
        # second differences
        d2 = d1[1:] - d1[:-1]  # 62
        # 8 max abs second diff
        max_ad2 = np.abs(d2).max() if d2.size else 0.0
        # 9 mean abs second diff
        mean_ad2 = np.abs(d2).mean() if d2.size else 0.0
        # 10 skewness
        if sd > 0:
            skew = ((x - mu) ** 3).mean() / (sd ** 3)
        else:
            skew = 0.0
        feats[i] = [mu, sd, mn, mx, max_ad1, mean_ad1, zc, max_ad2, mean_ad2, skew]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # feature extraction
    Z = extract_features(X_bytes)  # (n, F)
    n, f = Z.shape
    assert f == F

    # normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # logistic regression (softmax for 2 classes)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, F, C, mu[F], sd[F], W[F*C], b[C]
    out = struct.pack("<4i", MAGIC, X_bytes.shape[1], F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat infer: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // convert bytes to float: (byte/255)*8 - 4
        float vals[64];
        for (int j = 0; j < 64; j++) vals[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // feature extraction
        float sum = 0.0f, sum2 = 0.0f;
        float mn = vals[0], mx = vals[0];
        for (int j = 0; j < 64; j++) {
            float v = vals[j];
            sum += v;
            sum2 += v * v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = var > 0 ? sqrtf(var) : 0.0f;

        float d1[63];
        float max_ad1 = 0.0f, sum_ad1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float diff = vals[j + 1] - vals[j];
            d1[j] = diff;
            float ad = fabsf(diff);
            if (ad > max_ad1) max_ad1 = ad;
            sum_ad1 += ad;
        }
        float mean_ad1 = sum_ad1 / 63.0f;

        int zc = 0;
        for (int j = 1; j < 63; j++) {
            if (d1[j] * d1[j - 1] < 0) zc++;
        }

        float d2[62];
        float max_ad2 = 0.0f, sum_ad2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float diff = d1[j + 1] - d1[j];
            d2[j] = diff;
            float ad = fabsf(diff);
            if (ad > max_ad2) max_ad2 = ad;
            sum_ad2 += ad;
        }
        float mean_ad2 = (62 > 0) ? sum_ad2 / 62.0f : 0.0f;

        float skew = 0.0f;
        if (std > 0) {
            float sum3 = 0.0f;
            for (int j = 0; j < 64; j++) {
                float d = vals[j] - mean;
                sum3 += d * d * d;
            }
            skew = (sum3 / 64.0f) / (std * std * std);
        }

        // raw features
        float raw[10] = {mean, std, mn, mx, max_ad1, mean_ad1, (float)zc, max_ad2, mean_ad2, skew};

        // normalize
        for (int j = 0; j < 10; j++) {
            feat[j] = (raw[j] - mu[j]) / sd[j];
        }

        // linear scores
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 10; j++) s += feat[j] * W[(long)j * 2 + c];
            score[c] = s;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```