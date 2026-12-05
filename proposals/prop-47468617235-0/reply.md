```hypothesis
Family: label-poly2 (degree-2 polynomial features + linear model).  
Why: Optdigits pixels exhibit local stroke correlations; pairwise products capture interactions the linear model misses. With 2867 samples and strong L2, 2144 features should boost accuracy over label-linear (0.9613) while inference stays ~20k ops/item (well below label-knn).  
Failure: Dev accuracy ≤ 0.9613 or inference cost > 10× linear (>4000 ns/item).
```

```python
import json, math, struct, sys
import numpy as np

MAGIC = 0x504F4C32  # "POL2"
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    # Generate polynomial features up to degree 2 (including interactions)
    num_features = d + d * (d + 1) // 2  # 64 + 2080 = 2144
    Z = np.empty((n, num_features), dtype=np.float32)
    Z[:, :d] = X.astype(np.float32)
    idx = d
    for i in range(d):
        for j in range(i, d):
            Z[:, idx] = X[:, i].astype(np.float32) * X[:, j].astype(np.float32)
            idx += 1

    # Standardize
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # Linear model: W [num_features, C], b [C]
    W = (rng.uniform(-1, 1, (num_features, C)) * math.sqrt(6.0 / num_features)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            z, yy = Z[idx_batch], y[idx_batch]
            S = z @ W + b
            g = softmax_grad(S, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, d, num_features, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_features = hd[2], C = hd[3];
    if (d != 64 || num_features != 2144 || C != 10) {
        fprintf(stderr, "unexpected dimensions: d=%d, num_features=%d, C=%d\n", d, num_features, C);
        return 3;
    }
    long expected = 16 + 4L * ((long)num_features * 2 + (long)num_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + num_features;
    const float *W = std + num_features;
    const float *b = W + (long)num_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * num_features);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (float)xi[j];

        // Compute features
        // First d features: standardized original
        for (int j = 0; j < d; j++) {
            features[j] = (xf[j] - mean[j]) / std[j];
        }
        // Pairwise products
        int idx = d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                float prod = xf[i1] * xf[i2];
                features[idx] = (prod - mean[idx]) / std[idx];
                idx++;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < num_features; f++) {
            float val = features[f];
            if (val == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += val * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(features);
    free(scores);
    return 0;
}
```