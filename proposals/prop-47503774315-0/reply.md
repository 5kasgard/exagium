```hypothesis
Family: label-poly2 (quadratic polynomial classifier on normalized pixels).
Why: Optdigits pixels have local correlations (strokes) that linear models miss; degree-2 terms capture these with only 2145 features. Training uses the same deterministic Adam recipe as label-linear. Inference computes features on-device in ~21k FLOPs/item (far below knn/gbdt).
Failure signal: dev accuracy ≤ 0.9613 (linear baseline) → quadratic terms don't help here.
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


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    rng = np.random.default_rng(SEED)

    # Per-feature z-scoring (all ordinal)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mu) / std  # n x d

    # Polynomial features: [1, x1..xd, x1^2, x1x2, ..., xd^2]
    n = X.shape[0]
    feat_dim = 1 + d + d * (d + 1) // 2  # 2145
    Z = np.zeros((n, feat_dim), dtype=np.float32)
    Z[:, 0] = 1.0
    Z[:, 1:1 + d] = X
    idx = 1 + d
    for i in range(d):
        xi = X[:, i:i + 1]
        for j in range(i, d):
            Z[:, idx] = xi.ravel() * X[:, j]
            idx += 1

    k = feat_dim
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    params = [W]
    state = [(np.zeros_like(W), np.zeros_like(W))]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            z, yy = Z[idx_batch], y[idx_batch]
            S = z @ W
            g = softmax_grad(S, yy)
            grad = z.T @ g + L2 * W
            t += 1
            m, v = state[0]
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad * grad
            W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Weights: magic, d, C, feat_dim, mu[d], std[d], W[feat_dim*C]
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", magic, d, C, feat_dim)
    out += mu.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], feat_dim = hd[3];
    if (d != 64 || C != 10 || feat_dim != 2145) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * (d + d + (long)feat_dim * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *std = mu + d;
    const float *W = std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * feat_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        features[0] = 1.0f;
        for (int j = 0; j < d; j++) {
            features[1 + j] = (xi[j] - mu[j]) / std[j];
        }
        int idx = 1 + d;
        for (int i1 = 0; i1 < d; i1++) {
            float xi1 = features[1 + i1];
            for (int i2 = i1; i2 < d; i2++) {
                features[idx++] = xi1 * features[1 + i2];
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            const float *wc = W + (long)c * feat_dim;
            for (int f = 0; f < feat_dim; f++) sum += wc[f] * features[f];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```