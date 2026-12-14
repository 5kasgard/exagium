```hypothesis
Family: label-poly2 (degree-2 polynomial expansion + logistic regression).
Why: The 8x8 optdigits pixels have strong pairwise interactions (strokes, loops) that a linear model misses. A full quadratic expansion (64 + 2080 = 2144 features) captures these while keeping training convex and inference fast (≈21k FLOPs/item). We z-score each pixel first, then expand, so the model stays well-conditioned.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
"""label-poly2: degree-2 polynomial features on z-scored bytes, then logistic regression.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic 0x504F4C32 ("POL2")
  int32  d (input bytes, 64)
  int32  C (classes, 10)
  float32 mean[d], std[d]
  float32 W[feat][C]  (feat = d + d*(d+1)/2 = 2144)
  float32 b[C]"""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    # z-score per byte
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd
    # polynomial features: degree 1 + degree 2 (i<=j)
    n = Xn.shape[0]
    feat = d + d * (d + 1) // 2
    Z = np.empty((n, feat), dtype=np.float32)
    Z[:, :d] = Xn
    col = d
    for i in range(d):
        for j in range(i, d):
            Z[:, col] = Xn[:, i] * Xn[:, j]
            col += 1
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (feat, C)) * math.sqrt(6.0 / feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)          # (batch, C)
            gW = z.T @ grad + L2 * W        # (feat, C)
            gb = grad.sum(axis=0)           # (C,)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # write weights
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<3i", magic, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class index.
 * Weights layout (little-endian):
 *   uint32 magic 0x504F4C32, int32 d, int32 C
 *   float32 mean[d], std[d]
 *   float32 W[feat][C] (feat = d + d*(d+1)/2)
 *   float32 b[C] */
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
    uint32_t magic = *(uint32_t *)wb;
    if (magic != 0x504F4C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = *(int32_t *)(wb + 4);
    int C = *(int32_t *)(wb + 8);
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected d/C\n"); return 3; }
    int feat = d + d * (d + 1) / 2;          // 2144
    size_t expected = 12 + (size_t)d * 4 * 2 + (size_t)feat * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *mean = (const float *)(wb + 12);
    const float *std  = mean + d;
    const float *W    = (const float *)(std + d);
    const float *b    = W + (size_t)feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *z  = malloc(feat * sizeof(float));
    float *sc = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // degree-1
        memcpy(z, xn, d * sizeof(float));
        // degree-2 (i<=j)
        int idx = d;
        for (int u = 0; u < d; u++) {
            for (int v = u; v < d; v++) {
                z[idx++] = xn[u] * xn[v];
            }
        }
        // linear score
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int f = 0; f < feat; f++) {
            float zf = z[f];
            if (zf == 0.0f) continue;
            const float *wf = W + (size_t)f * C;
            for (int c = 0; c < C; c++) sc[c] += zf * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```