```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression).
Why: Optical digits exhibit stroke interactions (curves, crossings) that linear models miss; pairwise products capture these at modest cost. With 64 inputs, features = 1 + 64 + 64*65/2 = 2145; training is fast (Adam, same schedule as label-linear). Inference adds ~2k multiply-adds per item, still far below GBDT/MLP.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or CPU cost > 2× label-linear.
```
```python
"""label-poly2: degree-2 polynomial logistic regression for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x504F4C32, d, C, F
  float32 mean[d], std[d]
  float32 W[F][C] row-major (F = 1 + d + d*(d+1)/2, includes bias as feature 0)
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # 'POL2'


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
    rng = np.random.default_rng(SEED)

    # z-score per feature (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)

    # polynomial features: [1, z_i, z_i*z_j (i<=j)]
    F = 1 + d + d * (d + 1) // 2
    n = Z.shape[0]
    Phi = np.empty((n, F), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1 + d] = Z
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, idx] = Z[:, i] * Z[:, j]
            idx += 1

    # logistic regression with Adam
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            Xb, yb = Phi[idx_b], y[idx_b]
            S = Xb @ W
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            grad = (Xb.T @ P / len(yb)).astype(np.float32) + L2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<4i", MAGIC, d, C, F)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 infer: ./infer weights.bin in.rec N
 * Each input record: 64 bytes (uint8). Output: one byte class (0-9).
 * Weights format: int32 magic, d, C, F; float32 mean[d], std[d], W[F][C] row-major.
 * F = 1 + d + d*(d+1)/2. Feature 0 is constant 1.0.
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (d != 64 || C != 10 || F != 1 + d + d * (d + 1) / 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * d + 4L * d + 4L * F * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;           // [F][C] row-major

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = (float *)malloc(d * sizeof(float));
    float *feat = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        feat[0] = 1.0f;
        memcpy(feat + 1, z, d * sizeof(float));
        int idx = 1 + d;
        for (int u = 0; u < d; u++) {
            for (int v = u; v < d; v++) feat[idx++] = z[u] * z[v];
        }

        for (int c = 0; c < C; c++) logits[c] = 0.0f;
        for (int f = 0; f < F; f++) {
            float fv = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) logits[c] += fv * wf[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```