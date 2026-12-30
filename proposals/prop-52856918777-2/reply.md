```hypothesis
Family: label-anomfeat (anomaly-specific features + linear classifier).
Why: The injected anomalies (spike, level shift, frequency change) manifest strongly in global window statistics (mean, variance, autocorrelation, differences) that are more informative than raw quantized samples. A linear classifier on 10 handcrafted features should capture these with far fewer operations than the 64-dimensional linear model.
Failure: If dev accuracy does not exceed label-linear, or if feature computation overhead makes latency worse.
```

```python
"""Anomaly feature family: 10 handcrafted features per 64-byte window + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 10), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: max
    f[:, 2] = x.max(axis=1)
    # 3: min
    f[:, 3] = x.min(axis=1)
    # 4: mean absolute first difference
    diff1 = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 4] = diff1.mean(axis=1)
    # 5: mean absolute second difference
    diff2 = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2])
    f[:, 5] = diff2.mean(axis=1)
    # 6: autocorrelation at lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:, 6] = num / den
    # 7: spike count (samples > mean + 3*std)
    thr = f[:, 0:1] + 3 * f[:, 1:2]
    f[:, 7] = (x > thr).sum(axis=1)
    # 8: linear trend slope (time 0..63)
    t = np.arange(64, dtype=np.float32)
    t -= t.mean()
    num = (x * t).sum(axis=1)
    den = (t * t).sum()
    f[:, 8] = num / den
    # 9: residual std after linear detrend
    slope = f[:, 8:9]
    intercept = f[:, 0:1] - slope * t.mean()
    pred = intercept + slope * t
    res = x - pred
    f[:, 9] = res.std(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_features(X)
    rng = np.random.default_rng(SEED)
    # z-score features
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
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
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, n_features, n_classes, mu[10], sd[10], W[10*C], b[C]
    out = struct.pack("<3i", MAGIC, k, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Anomaly feature family: ./infer weights.bin in.rec N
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
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (k != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (k * 2 + k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + k;
    const float *W = sd + k;
    const float *b = W + (long)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], z[10], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        // compute features
        float sum = 0, sum2 = 0, maxv = -1, minv = 256;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 1e-8f);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        // first diff
        float diff1_sum = 0;
        for (int j = 1; j < 64; j++) diff1_sum += fabsf(xi[j] - xi[j-1]);
        feat[4] = diff1_sum / 63.0f;
        // second diff
        float diff2_sum = 0;
        for (int j = 2; j < 64; j++) diff2_sum += fabsf(xi[j] - 2*xi[j-1] + xi[j-2]);
        feat[5] = diff2_sum / 62.0f;
        // autocorr lag 1
        float num = 0, den = 0;
        for (int j = 0; j < 63; j++) {
            float a = xi[j] - mean;
            float b = xi[j+1] - mean;
            num += a * b;
            den += a * a;
        }
        feat[6] = (den > 0) ? num / den : 0;
        // spike count
        float thr = mean + 3 * std;
        int spikes = 0;
        for (int j = 0; j < 64; j++) if (xi[j] > thr) spikes++;
        feat[7] = (float)spikes;
        // linear trend slope
        float t_sum = 0, t2_sum = 0, xt_sum = 0;
        for (int j = 0; j < 64; j++) {
            float t = j - 31.5f;
            t_sum += t;
            t2_sum += t * t;
            xt_sum += xi[j] * t;
        }
        feat[8] = (t2_sum > 0) ? xt_sum / t2_sum : 0;
        // residual std after linear detrend
        float slope = feat[8];
        float intercept = mean - slope * 31.5f;
        float res_sum2 = 0;
        for (int j = 0; j < 64; j++) {
            float pred = intercept + slope * (j - 31.5f);
            float r = xi[j] - pred;
            res_sum2 += r * r;
        }
        feat[9] = sqrtf(res_sum2 / 64.0f);
        // standardize
        for (int j = 0; j < 10; j++) z[j] = (feat[j] - mu[j]) / sd[j];
        // linear score
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 10; j++) s += z[j] * W[(long)j * 2 + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```