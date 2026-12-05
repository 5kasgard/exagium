```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression).
Why: Optdigits pixels have local correlations; a linear model ignores pairwise interactions. Adding all quadratic terms (including squares) gives 2145 features, still small enough for fast exact inference. With L2-regularized multinomial logistic regression trained by Adam (same recipe as label-linear) we expect to surpass label-linear's 0.9613 dev accuracy.
Failure: If dev accuracy ≤ 0.9613 the extra features do not help and the family is not worthwhile.
```

```python
"""label-poly2: polynomial (degree 2) logistic regression for fixed-size byte items.
train.py  card.json  train.in  train.key  weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic = 0x504F4C32  ('POL2')
  int32  d                (input bytes, 64)
  int32  nfeat            (1 + d + d*(d+1)/2 = 2145)
  int32  C                (classes, 10)
  float32 mean[d]
  float32 std[d]
  float32 W[nfeat * C]    (row-major: feature-major, then class)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(Z):
    """Z: (n, d) normalized float32. Return (n, nfeat) with bias, linear, quadratic (i<=j)."""
    n, d = Z.shape
    nfeat = 1 + d + d * (d + 1) // 2
    Phi = np.empty((n, nfeat), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1 + d] = Z
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = Z[:, i] * Z[:, j]
            col += 1
    return Phi


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Normalize per feature (ordinal z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Polynomial features
    Phi = poly_features(Z)
    n, nfeat = Phi.shape

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    params = [W]
    state = [(np.zeros_like(W), np.zeros_like(W))]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            # Softmax gradient
            logits = phi @ W
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            grad = (phi.T @ P / len(yy)).astype(np.float32) + L2 * W
            t += 1
            m, v = state[0]
            m *= 0.9; m += 0.1 * grad
            v *= 0.999; v += 0.001 * grad * grad
            W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    magic = 0x504F4C32
    out = struct.pack("<4i", magic, d, nfeat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts 0..16). Output: one byte class index.
 * Weights format (little-endian):
 *   uint32 magic = 0x504F4C32
 *   int32  d, nfeat, C
 *   float32 mean[d], std[d]
 *   float32 W[nfeat * C]  (row-major: feature-major, then class)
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * nfeat * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize */
        float norm[64];
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        /* Polynomial features: bias, linear, quadratic (i<=j) */
        int idx = 0;
        feat[idx++] = 1.0f;
        for (int j = 0; j < d; j++) feat[idx++] = norm[j];
        for (int ii = 0; ii < d; ii++)
            for (int jj = ii; jj < d; jj++)
                feat[idx++] = norm[ii] * norm[jj];
        if (idx != nfeat) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        /* Logits = W^T * feat */
        for (int c = 0; c < C; c++) logits[c] = 0.0f;
        for (int f = 0; f < nfeat; f++) {
            const float *wf = W + (long)f * C;
            float val = feat[f];
            for (int c = 0; c < C; c++) logits[c] += val * wf[c];
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```