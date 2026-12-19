```hypothesis
Family: label-diff-linear – a linear model on engineered temporal features (raw samples, first/second differences, global statistics).  
Why: Anomalies (spikes, level shifts, frequency changes) manifest as local discontinuities or spectral changes; differences amplify these while global stats capture shifts. A linear model on such features should detect anomalies better than per-sample z-scored linear baseline.  
Failure signal: Dev accuracy ≤ label-linear baseline (≈0.90) or inference cost per item significantly higher.
```

```python
"""label-diff-linear: linear model on temporal features (raw, diff1, diff2, global stats).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54444C4E  # "TDLN"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: uint8[64] -> float32[193]
    f = np.empty(193, dtype=np.float32)
    # raw
    f[0:64] = x.astype(np.float32)
    # first differences (63)
    f[64:127] = (x[1:].astype(np.float32) - x[:-1].astype(np.float32))
    # second differences (62)
    f[127:189] = (x[2:].astype(np.float32) - 2*x[1:-1].astype(np.float32) + x[:-2].astype(np.float32))
    # global stats (4)
    mean = x.mean()
    std = x.std() or 1.0
    f[189] = mean
    f[190] = std
    f[191] = x.max()
    f[192] = x.min()
    return f

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    n = len(train_recs)
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    # Build feature matrix
    X = np.zeros((n, 193), dtype=np.float32)
    for i, rec in enumerate(train_recs):
        X[i] = extract_features(np.frombuffer(rec, dtype=np.uint8))
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    # Per-feature z-scoring on training data
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    # Train linear model (logistic regression) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (193, C)) * math.sqrt(6.0 / 193)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Write weights.bin
    # Header: magic, n_features, C, reserved
    hdr = struct.pack("<4i", MAGIC, 193, C, 0)
    out = hdr + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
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

static void compute_features(const unsigned char *x, float *feat, const float *mu, const float *sd) {
    // raw (64)
    for (int i = 0; i < 64; i++) feat[i] = (float)x[i];
    // first differences (63)
    for (int i = 1; i < 64; i++) feat[63 + i] = (float)x[i] - (float)x[i-1];
    // second differences (62)
    for (int i = 2; i < 64; i++) feat[126 + i] = (float)x[i] - 2.0f*(float)x[i-1] + (float)x[i-2];
    // global stats (4)
    float sum = 0.0f, sum2 = 0.0f, maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v; sum2 += v*v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean*mean);
    if (std == 0.0f) std = 1.0f;
    feat[189] = mean;
    feat[190] = std;
    feat[191] = maxv;
    feat[192] = minv;
    // z-score in place
    for (int i = 0; i < 193; i++) feat[i] = (feat[i] - mu[i]) / sd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54444C4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (nfeat != 193 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)nfeat * 2 * 4 + (size_t)nfeat * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + nfeat;
    const float *W = sd + nfeat;
    const float *b = W + (size_t)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, mu, sd);
        logits[0] = b[0]; logits[1] = b[1];
        for (int f = 0; f < nfeat; f++) {
            float v = feat[f];
            logits[0] += v * W[f * 2 + 0];
            logits[1] += v * W[f * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```