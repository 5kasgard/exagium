```hypothesis
Family: label-feat-linear. Hand-crafted 10 statistical features (mean, std, max, min, max/mean abs 1st diff, zero-crossings, max/mean abs 2nd diff) capture spikes, level shifts, and frequency changes better than per-byte linear model. Linear classifier on these features should be more accurate and faster (10 vs 64 features). Failure: dev accuracy ≤ label-linear or inference cost not lower.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FEAT_DIM = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_feats(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, FEAT_DIM), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.max(axis=1)
    f[:, 3] = x.min(axis=1)
    d1 = np.diff(x, axis=1)
    ad1 = np.abs(d1)
    f[:, 4] = ad1.max(axis=1)
    f[:, 5] = ad1.mean(axis=1)
    # zero crossings of d1
    signs = np.sign(d1)
    f[:, 6] = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    d2 = np.diff(d1, axis=1)
    ad2 = np.abs(d2)
    f[:, 7] = ad2.max(axis=1)
    f[:, 8] = ad2.mean(axis=1)
    f[:, 9] = f[:, 2] - f[:, 3]  # range
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_feats(X)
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
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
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
    # write weights: magic, feat_dim, classes, W[k][C], b[C]
    magic = 0x46454154  # "FEAT"
    out = struct.pack("<3i", magic, k, C)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (C != 2 || k != 10 || nw != 12 + 4L * k * C + 4L * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3), *b = W + (long)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        // compute features
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean * mean));
        feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;
        float max_ad1 = 0, sum_ad1 = 0;
        int zero_cross = 0;
        float prev_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float d1 = xi[j + 1] - xi[j];
            float ad1 = fabsf(d1);
            if (ad1 > max_ad1) max_ad1 = ad1;
            sum_ad1 += ad1;
            if (j > 0) {
                if (prev_d1 * d1 < 0) zero_cross++;
            }
            prev_d1 = d1;
        }
        feat[4] = max_ad1; feat[5] = sum_ad1 / 63.0f; feat[6] = (float)zero_cross;
        float max_ad2 = 0, sum_ad2 = 0;
        float prev_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float d1_1 = xi[j + 1] - xi[j];
            float d1_2 = xi[j + 2] - xi[j + 1];
            float d2 = d1_2 - d1_1;
            float ad2 = fabsf(d2);
            if (ad2 > max_ad2) max_ad2 = ad2;
            sum_ad2 += ad2;
        }
        feat[7] = max_ad2; feat[8] = sum_ad2 / 62.0f;
        feat[9] = maxv - minv;
        // linear score
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < k; f++) {
            float w0 = W[f * C + 0];
            float w1 = W[f * C + 1];
            score[0] += feat[f] * w0;
            score[1] += feat[f] * w1;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```