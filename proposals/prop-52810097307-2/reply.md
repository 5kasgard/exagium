```hypothesis
Family: label-diff-linear. Adds first and second differences to the 64 raw samples, then trains a linear classifier on the 189 features. Anomalies (spikes, level shifts, frequency changes) create sharp local deviations in differences, which a linear model on raw samples misses. The extra features cost only ~189 multiply-adds per inference (still microseconds). If dev accuracy does not exceed label-linear by >0.5%, the hypothesis fails.
```

```python
"""label-diff-linear: linear classifier on raw samples + 1st/2nd differences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic 0x4449464C ('DIFL')
  int32 n_features (189)
  int32 n_classes (2)
  float32 mean[n_features]
  float32 std[n_features]
  float32 weight[n_features * n_classes] (row-major)
  float32 bias[n_classes]
"""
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


def expand(X):  # X: (n, 64) uint8
    Xf = X.astype(np.float32)
    d1 = Xf[:, 1:] - Xf[:, :-1]           # 63
    d2 = d1[:, 1:] - d1[:, :-1]           # 62
    return np.concatenate([Xf, d1, d2], axis=1)  # (n, 189)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = expand(X)                          # (n, 189)
    n, k = Z.shape

    # z-score per feature on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<3i", 0x4449464C, k, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear infer.c
 * ./infer weights.bin in.rec N
 * Reads N input records (64 bytes each), writes N output records (1 byte class).
 * Weights format: see train.py.
 */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 12 || hdr[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hdr[1], C = hdr[2];
    if (C != 2 || k != 189) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + 4L * k * 2 + 4L * k * C + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hdr + 3);
    const float *sd = mu + k;
    const float *W  = sd + k;
    const float *b  = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[189], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }

        // raw samples
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first differences
        for (int j = 0; j < 63; j++) feat[64 + j] = feat[j+1] - feat[j];
        // second differences
        for (int j = 0; j < 62; j++) feat[127 + j] = feat[64 + j + 1] - feat[64 + j];

        // normalize and linear score
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < k; j++) {
            float z = (feat[j] - mu[j]) / sd[j];
            score[0] += z * W[(long)j * C + 0];
            score[1] += z * W[(long)j * C + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```