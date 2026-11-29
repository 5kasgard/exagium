```hypothesis
Family: label-block4 (linear on 2x2 block statistics).
Why: 8x8 digits have local stroke structure; 2x2 block features (sum, H/V/D contrasts) capture orientation and density better than raw pixels. Same table-lookup inference cost as label-linear (64 features × 10 classes) but more informative features.
Failure: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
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


def extract_block_features(X):
    n = X.shape[0]
    F = np.zeros((n, 64), dtype=np.float32)
    for bi in range(4):
        for bj in range(4):
            block_idx = bi * 4 + bj
            base = (bi * 2) * 8 + bj * 2
            p00 = X[:, base].astype(np.float32)
            p01 = X[:, base + 1].astype(np.float32)
            p10 = X[:, base + 8].astype(np.float32)
            p11 = X[:, base + 9].astype(np.float32)
            F[:, block_idx * 4 + 0] = p00 + p01 + p10 + p11
            F[:, block_idx * 4 + 1] = np.abs(p00 - p01) + np.abs(p10 - p11)
            F[:, block_idx * 4 + 2] = np.abs(p00 - p10) + np.abs(p01 - p11)
            F[:, block_idx * 4 + 3] = np.abs(p00 - p11) + np.abs(p01 - p10)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    X = extract_block_features(X_raw)
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X_std = (X - mu) / sd

    H = 0
    W1 = np.zeros((d, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_std[idx], y[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    feat_min = np.zeros(d, np.float32)
    feat_max = np.zeros(d, np.float32)
    for j in range(d):
        ftype = j % 4
        if ftype == 0:
            feat_min[j], feat_max[j] = 0.0, 64.0
        else:
            feat_min[j], feat_max[j] = 0.0, 32.0

    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        bins = feat_min[j] + (np.arange(256) + 0.5) * (feat_max[j] - feat_min[j]) / 256.0
        standardized = (bins - mu[j]) / sd[j]
        T[j] = standardized[:, None] * W1[j, :]

    out = struct.pack("<4i", 0x424C4F43, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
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

static void compute_block_features(const unsigned char *x, float *feat) {
    for (int bi = 0; bi < 4; bi++) {
        for (int bj = 0; bj < 4; bj++) {
            int base = (bi * 2) * 8 + bj * 2;
            float p00 = x[base];
            float p01 = x[base + 1];
            float p10 = x[base + 8];
            float p11 = x[base + 9];
            int idx = (bi * 4 + bj) * 4;
            feat[idx + 0] = p00 + p01 + p10 + p11;
            feat[idx + 1] = fabsf(p00 - p01) + fabsf(p10 - p11);
            feat[idx + 2] = fabsf(p00 - p10) + fabsf(p01 - p11);
            feat[idx + 3] = fabsf(p00 - p11) + fabsf(p01 - p10);
        }
    }
}

static inline int quantize_feature(float val, int ftype) {
    float minv, maxv;
    if (ftype == 0) { minv = 0.0f; maxv = 64.0f; }
    else { minv = 0.0f; maxv = 32.0f; }
    float bin_f = (val - minv) / (maxv - minv) * 256.0f;
    int bin = (int)floorf(bin_f);
    if (bin < 0) bin = 0;
    if (bin > 255) bin = 255;
    return bin;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x424C4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (d != 64 || H != 0 || C != 10 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float feat[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_block_features(xi, feat);
        for (int c = 0; c < C; c++) acc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            int ftype = j % 4;
            int bin = quantize_feature(feat[j], ftype);
            const float *t = T + ((long)j * 256 + bin) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```