```hypothesis
Family: label-feat-linear (feature-based linear model on 10 handcrafted time-series features).
Why: Anomalies (spike, level shift, frequency change) are global statistical deviations in the 64-sample window. Features like mean, variance, autocorrelation, and difference statistics capture these efficiently, allowing a linear classifier to separate classes with far fewer parameters (10 features × 2 classes) than per-byte linear models (64×256 tables). Inference cost is ~200 FLOPs/item vs ~32k for label-linear.
Failure signal: Dev accuracy ≤ label-linear baseline, or inference ns/item not significantly lower.
```

```python
"""label-feat-linear: linear model on 10 handcrafted features from 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x46454154, n_feat (10), n_class (2), feat_mean[10], feat_std[10], W[10,2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
N_FEAT = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # arr: uint8[64], convert to float approx (x+4)/8*255 -> x = (byte/255)*8 - 4
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(x):
    # x: float32[64]
    n = len(x)
    mean = x.mean()
    std = x.std()
    mn, mx = x.min(), x.max()
    rng = mx - mn
    diff = x[1:] - x[:-1]  # 63
    mean_diff = diff.mean()
    std_diff = diff.std()
    mean_abs_diff = np.abs(diff).mean()
    # autocorrelation lag 1 and 2
    xc = x - mean
    denom = np.dot(xc, xc)
    if denom == 0:
        acf1 = acf2 = 0.0
    else:
        acf1 = np.dot(xc[:-1], xc[1:]) / denom
        acf2 = np.dot(xc[:-2], xc[2:]) / denom
    return np.array([mean, std, mn, mx, rng, mean_diff, std_diff, mean_abs_diff, acf1, acf2], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # compute features
    X_feat = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(bytes_to_float(X_bytes[i]))

    # standardize features on training set
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (X_feat - feat_mean) / feat_std  # n x 10

    # train linear softmax with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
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

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # write weights
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void compute_features(const unsigned char *bytes, float *feat, const float *fmean, const float *fstd) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    float std = 0.0f, mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        std += d*d;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    std = sqrtf(std / 64.0f);
    float rng = mx - mn;

    float diff[63];
    float mean_diff = 0.0f, std_diff = 0.0f, mean_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff[i] = x[i+1] - x[i];
        mean_diff += diff[i];
        mean_abs_diff += fabsf(diff[i]);
    }
    mean_diff /= 63.0f;
    mean_abs_diff /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff[i] - mean_diff;
        std_diff += d*d;
    }
    std_diff = sqrtf(std_diff / 63.0f);

    // autocorr lag 1, 2
    float xc[64];
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) {
        xc[i] = x[i] - mean;
        denom += xc[i]*xc[i];
    }
    float acf1 = 0.0f, acf2 = 0.0f;
    if (denom != 0.0f) {
        for (int i = 0; i < 63; i++) acf1 += xc[i]*xc[i+1];
        for (int i = 0; i < 62; i++) acf2 += xc[i]*xc[i+2];
        acf1 /= denom;
        acf2 /= denom;
    }

    float raw[10] = {mean, std, mn, mx, rng, mean_diff, std_diff, mean_abs_diff, acf1, acf2};
    for (int i = 0; i < 10; i++) feat[i] = (raw[i] - fmean[i]) / fstd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L*(n_feat + n_feat + n_feat*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fmean = (const float *)(hd + 3);
    const float *fstd  = fmean + n_feat;
    const float *W     = fstd + n_feat;
    const float *b     = W + n_feat*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, fmean, fstd);
        for (int c = 0; c < C; c++) {
            score[c] = b[c];
            for (int f = 0; f < n_feat; f++) score[c] += feat[f] * W[f*C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```