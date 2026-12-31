```hypothesis
Family tsfeat: linear classifier on handcrafted time-series features (64 raw samples, 63 first diffs, 62 second diffs, 10 global stats = 199 features). Anomalies (spikes, level shifts, frequency changes) manifest distinctly in difference and global features, which a linear model separates better than raw bytes alone. Expected to exceed 0.988 dev accuracy at ~5k instructions/item. Failure if accuracy < 0.980 or instructions > 20k.
```
```python
"""tsfeat: linear model on time-series features for anomaly detection.
Features: 64 raw samples + 63 first diffs + 62 second diffs + 10 global stats = 199.
Train: logistic regression with Adam, L2, fixed seed. Export feature norms and weights."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (64,) uint8
    x = x.astype(np.float32)
    feats = []
    # per-position
    feats.append(x)
    # first differences
    d1 = x[1:] - x[:-1]
    feats.append(d1)
    # second differences
    d2 = d1[1:] - d1[:-1]
    feats.append(d2)
    # global stats on raw bytes
    feats.append(np.array([x.mean()], np.float32))
    feats.append(np.array([x.std()], np.float32))
    feats.append(np.array([x.min()], np.float32))
    feats.append(np.array([x.max()], np.float32))
    # median, q1, q3 via sorting
    sx = np.sort(x)
    feats.append(np.array([sx[32]], np.float32))  # median
    feats.append(np.array([sx[16]], np.float32))  # q1
    feats.append(np.array([sx[48]], np.float32))  # q3
    # zero crossings of dequantized signal (center 127.5)
    zc = np.sum((x[:-1] - 127.5) * (x[1:] - 127.5) < 0)
    feats.append(np.array([zc], np.float32))
    # level shift: last 16 mean - first 16 mean
    feats.append(np.array([x[48:].mean() - x[:16].mean()], np.float32))
    # max abs d1
    feats.append(np.array([np.max(np.abs(d1))], np.float32))
    # max abs d2
    feats.append(np.array([np.max(np.abs(d2))], np.float32))
    # sum squared d2 (high freq energy)
    feats.append(np.array([np.sum(d2*d2)], np.float32))
    return np.concatenate(feats)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X = np.array([extract_features(np.frombuffer(r, np.uint8)) for r in train_recs], np.float32)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    n, d = X.shape
    assert d == 199
    C = card["classes"]
    # normalize features
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    # train logistic regression
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # export: magic, d, C, mean[d], std[d], W[d*C], b[C]
    magic = 0x54534654  # 'TSFT'
    out = struct.pack("<3i", magic, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Features: 64 raw + 63 diff1 + 62 diff2 + 10 global = 199.
 * Linear model: score = bias + feats @ weights. */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54534654) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2];
    if (d != 199 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * d * 2 + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *mean = (float *)(hd + 3);
    float *std = mean + d;
    float *W = std + d;
    float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feats = malloc(sizeof(float) * d);
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        int idx = 0;
        // per-position
        for (int j = 0; j < 64; j++) feats[idx++] = xf[j];
        // first differences
        float d1[63];
        for (int j = 0; j < 63; j++) { d1[j] = xf[j+1] - xf[j]; feats[idx++] = d1[j]; }
        // second differences
        float d2[62];
        for (int j = 0; j < 62; j++) { d2[j] = d1[j+1] - d1[j]; feats[idx++] = d2[j]; }
        // global stats
        float sum = 0, sum_sq = 0, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum_sq += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean_x = sum / 64.0f;
        float var_x = sum_sq / 64.0f - mean_x * mean_x;
        float std_x = var_x > 0 ? sqrtf(var_x) : 0.0f;
        feats[idx++] = mean_x;
        feats[idx++] = std_x;
        feats[idx++] = minv;
        feats[idx++] = maxv;
        // counting sort for median, q1, q3
        int counts[256] = {0};
        for (int j = 0; j < 64; j++) counts[xi[j]]++;
        int cum = 0;
        float median = 0, q1 = 0, q3 = 0;
        for (int v = 0; v < 256; v++) {
            cum += counts[v];
            if (cum > 32 && median == 0) median = (float)v;
            if (cum > 16 && q1 == 0) q1 = (float)v;
            if (cum > 48 && q3 == 0) q3 = (float)v;
        }
        feats[idx++] = median;
        feats[idx++] = q1;
        feats[idx++] = q3;
        // zero crossings of dequantized signal (center 127.5)
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float v1 = xi[j] - 127.5f;
            float v2 = xi[j+1] - 127.5f;
            if (v1 * v2 < 0) zc++;
        }
        feats[idx++] = (float)zc;
        // level shift
        float sum_first = 0, sum_last = 0;
        for (int j = 0; j < 16; j++) sum_first += xf[j];
        for (int j = 48; j < 64; j++) sum_last += xf[j];
        feats[idx++] = sum_last / 16.0f - sum_first / 16.0f;
        // max abs d1
        float max_abs_d1 = 0;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > max_abs_d1) max_abs_d1 = a; }
        feats[idx++] = max_abs_d1;
        // max abs d2
        float max_abs_d2 = 0;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > max_abs_d2) max_abs_d2 = a; }
        feats[idx++] = max_abs_d2;
        // sum squared d2
        float sum_sq_d2 = 0;
        for (int j = 0; j < 62; j++) sum_sq_d2 += d2[j] * d2[j];
        feats[idx++] = sum_sq_d2;
        // normalize and score
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < d; j++) {
            float f = (feats[j] - mean[j]) / (std[j] > 0 ? std[j] : 1.0f);
            for (int c = 0; c < C; c++) score[c] += f * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```