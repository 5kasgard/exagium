```hypothesis
Family: label-anom (linear on hand-crafted time-series features).
Why: Anomalies are spike, level shift, frequency change in noisy sinusoids. Raw bytes lose temporal structure; adding first/second differences and global statistics captures these patterns better than per-position linear model. A linear model on 256 features (64 raw, 63 diff1, 62 diff2, 4 global, 63 abs diff1) remains fast in C.
Failure: If dev accuracy <= label-linear, or inference cost > 2x label-linear.
```

```python
"""label-anom: linear model on hand-crafted features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
NFEAT = 256  # 64 raw + 63 d1 + 62 d2 + 4 global + 63 |d1|


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8
    xf = x.astype(np.float32)
    feat = np.empty(NFEAT, dtype=np.float32)
    # raw
    feat[0:64] = xf
    # first differences
    d1 = xf[1:] - xf[:-1]  # 63
    feat[64:127] = d1
    # second differences
    d2 = xf[2:] - 2.0 * xf[1:-1] + xf[:-2]  # 62
    feat[127:189] = d2
    # global stats
    mean = xf.mean()
    std = xf.std()
    feat[189] = mean
    feat[190] = std
    feat[191] = xf.max()
    feat[192] = xf.min()
    # absolute first differences
    feat[193:256] = np.abs(d1)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # feature matrix
    X = np.zeros((n, NFEAT), dtype=np.float32)
    for i in range(n):
        X[i] = extract_features(X_raw[i])

    # normalize features
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = (X - mu) * inv_sd

    # linear model (H=0)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, C)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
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
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # magic, n_features, n_classes
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    # per-feature mean and inv_std
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    # weights and bias
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anom infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // raw
    for (int i = 0; i < 64; i++) feat[i] = xf[i];
    // first differences
    for (int i = 0; i < 63; i++) feat[64 + i] = xf[i + 1] - xf[i];
    // second differences
    for (int i = 0; i < 62; i++) feat[127 + i] = xf[i + 2] - 2.0f * xf[i + 1] + xf[i];
    // global stats
    float mean = 0.0f, maxv = xf[0], minv = xf[0];
    for (int i = 0; i < 64; i++) {
        mean += xf[i];
        if (xf[i] > maxv) maxv = xf[i];
        if (xf[i] < minv) minv = xf[i];
    }
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float std = sqrtf(var);
    feat[189] = mean;
    feat[190] = std;
    feat[191] = maxv;
    feat[192] = minv;
    // absolute first differences
    for (int i = 0; i < 63; i++) {
        float v = feat[64 + i];
        feat[193 + i] = v >= 0.0f ? v : -v;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 256 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + (long)F * 8L + (long)F * C * 4L + (long)C * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(wb + 12);
    const float *inv_sd = mu + F;
    const float *W = inv_sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[256];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize and linear score
        scores[0] = b[0];
        scores[1] = b[1];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - mu[f]) * inv_sd[f];
            scores[0] += z * W[(long)f * C + 0];
            scores[1] += z * W[(long)f * C + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```