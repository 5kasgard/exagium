```hypothesis
Family: label-stat. Anomalies (spike, level shift, frequency change) strongly affect global statistics of the 64-sample window. A linear model on a small set of handcrafted features (mean, std, min, max, median, quartiles, zero-crossing rate, max diff, total variation) should capture these changes better than per-sample linear weights, while being much faster at inference (only 10 features vs 64×256 lookup tables). Failure: dev accuracy not higher than label-linear, or feature computation overhead makes it slower.
```

```python
"""label-stat: statistical features + logistic regression for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
N_FEAT = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = X[i].astype(np.float32)
        # 0: mean
        feats[i,0] = x.mean()
        # 1: std
        feats[i,1] = x.std()
        # 2: min
        feats[i,2] = x.min()
        # 3: max
        feats[i,3] = x.max()
        # sort for percentiles
        xs = np.sort(x)
        # 4: median
        feats[i,4] = xs[32]
        # 5: q1 (25th percentile)
        feats[i,5] = xs[16]
        # 6: q3 (75th percentile)
        feats[i,6] = xs[48]
        # 7: zero-crossing rate (center at median)
        centered = x - feats[i,4]
        zc = ((centered[:-1] * centered[1:]) < 0).sum()
        feats[i,7] = zc / 63.0
        # 8: max absolute consecutive difference
        diff = np.abs(np.diff(x))
        feats[i,8] = diff.max()
        # 9: total variation (sum of absolute diffs)
        feats[i,9] = diff.sum()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64

    feats = compute_features(X)
    # standardize on train
    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((feats - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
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
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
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
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes 10 statistical features per 64-byte window, standardizes, linear classification. */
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

/* compute 10 features from 64 uint8 samples */
static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    uint16_t hist[256] = {0};
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
        hist[x[i]]++;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean * mean);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;

    /* percentiles via counting sort */
    int cum = 0;
    float median = 0, q1 = 0, q3 = 0;
    for (int v = 0; v < 256; v++) {
        cum += hist[v];
        if (cum >= 32 && median == 0) median = (float)v;
        if (cum >= 16 && q1 == 0) q1 = (float)v;
        if (cum >= 48 && q3 == 0) q3 = (float)v;
        if (median && q1 && q3) break;
    }
    feat[4] = median;
    feat[5] = q1;
    feat[6] = q3;

    /* zero-crossing rate around median */
    int zc = 0;
    float prev = (float)x[0] - median;
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i] - median;
        if (prev * cur < 0) zc++;
        prev = cur;
    }
    feat[7] = (float)zc / 63.0f;

    /* max abs diff and total variation */
    float max_diff = 0.0f, tot_var = 0.0f;
    for (int i = 1; i < 64; i++) {
        float diff = fabsf((float)x[i] - (float)x[i-1]);
        tot_var += diff;
        if (diff > max_diff) max_diff = diff;
    }
    feat[8] = max_diff;
    feat[9] = tot_var;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 10 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[256];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - f_mean[f]) / f_std[f];
            for (int c = 0; c < C; c++) score[c] += z * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```