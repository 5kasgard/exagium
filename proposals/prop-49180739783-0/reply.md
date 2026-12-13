```hypothesis
Family: label-poly2 (degree-2 polynomial features + linear model).
Why: Opendigits 8x8 pixels have strong local interactions (edges, curves) that a linear model misses. Explicit pairwise products of z-scored pixels capture these at inference cost O(d^2) = 4096 multiply-adds, still far below MLP/GBDT. Training stays convex (logistic regression) so it's deterministic and fast.
Failure signal: dev accuracy ≤ 0.965 (does not meaningfully beat label-linear's 0.9613).
```

```python
"""label-poly2: linear model on degree-2 polynomial features of z-scored pixels.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x504F4C32 ("POL2")
  int32  d (input bytes, 64)
  int32  D (expanded features, d + d*(d+1)//2 = 2144)
  int32  C (classes, 10)
  float32 mean[d]
  float32 std[d]
  float32 W[D][C]  (row-major)
  float32 b[C]
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"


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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 10

    # z-score per pixel (all ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # degree-2 expansion: [z, z_i*z_j for i<=j]
    n = Z.shape[0]
    D = d + d * (d + 1) // 2
    Zexp = np.empty((n, D), dtype=np.float32)
    Zexp[:, :d] = Z
    col = d
    for i in range(d):
        zi = Z[:, i]
        for j in range(i, d):
            Zexp[:, col] = zi * Z[:, j]
            col += 1

    # logistic regression with Adam (same hyperparams as label-linear)
    rng = np.random.default_rng(SEED)
    W = np.zeros((D, C), np.float32)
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

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zexp[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<4i", MAGIC, d, D, C)
    out += mu.astype(np.float32).tobytes()
    out += sd.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8 pixels). Output: 1 byte class (0-9).
 * Weights format (see train.py): magic, d, D, C, mean[d], std[d], W[D][C], b[C].
 * All floats are IEEE-754 little-endian (float32).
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], D = (int)hd[2], C = (int)hd[3];
    if (d != 64 || C != 10 || D != d + d*(d+1)/2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    size_t expected = 16 + (size_t)d*4*2 + (size_t)D*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std  = mean + d;
    const float *W    = (const float *)(std + d);
    const float *b    = W + (size_t)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *zexp = malloc(D * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld: %u bytes, expected %d\n", i, k, d); return 3; }

        /* z-score */
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        /* degree-2 expansion */
        memcpy(zexp, z, d * sizeof(float));
        int col = d;
        for (int u = 0; u < d; u++) {
            float zu = z[u];
            for (int v = u; v < d; v++) {
                zexp[col++] = zu * z[v];
            }
        }

        /* linear classification */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int k = 0; k < D; k++) {
            float zk = zexp[k];
            const float *wk = W + (size_t)k * C;
            for (int c = 0; c < C; c++) scores[c] += zk * wk[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```