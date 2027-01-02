```hypothesis
We propose a linear model on six handcrafted time-series features: overall mean, std, max absolute first difference, max absolute second difference, mean difference between first/second half, and max absolute deviation from mean. These directly target the three anomaly types (spike, level shift, frequency change) with minimal compute. If dev accuracy does not beat label-linear, the features lack expressive power for the noise distribution.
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


def compute_features(X):
    # X: (n, 64) uint8
    Xf = X.astype(np.float32)
    n = Xf.shape[0]
    feats = np.zeros((n, 6), dtype=np.float32)
    feats[:, 0] = Xf.mean(axis=1)                         # mean
    feats[:, 1] = Xf.std(axis=1)                          # std
    diff1 = np.abs(Xf[:, 1:] - Xf[:, :-1])
    feats[:, 2] = diff1.max(axis=1)                       # max |first diff|
    diff2 = np.abs(Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2])
    feats[:, 3] = diff2.max(axis=1)                       # max |second diff|
    feats[:, 4] = Xf[:, :32].mean(axis=1) - Xf[:, 32:].mean(axis=1)  # half-window mean diff
    feats[:, 5] = np.abs(Xf - Xf.mean(axis=1, keepdims=True)).max(axis=1)  # max |dev from mean|
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    X = compute_features(X_bytes)
    n, d = X.shape
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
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
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x4C464D4C  # "LFML"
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
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    feat[0] = mean;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    feat[1] = sqrtf(var / 64.0f);

    float max_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf((float)x[i + 1] - (float)x[i]);
        if (d > max_d1) max_d1 = d;
    }
    feat[2] = max_d1;

    float max_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf((float)x[i + 2] - 2.0f * (float)x[i + 1] + (float)x[i]);
        if (d > max_d2) max_d2 = d;
    }
    feat[3] = max_d2;

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += x[i];
    for (int i = 32; i < 64; i++) sum_second += x[i];
    feat[4] = sum_first / 32.0f - sum_second / 32.0f;

    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = fabsf((float)x[i] - mean);
        if (d > max_dev) max_dev = d;
    }
    feat[5] = max_dev;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x4C464D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 6 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 8L * d + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[6], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int j = 0; j < d; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < d; j++) {
            float f = feat[j];
            for (int c = 0; c < C; c++) score[c] += f * W[(long)j * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```