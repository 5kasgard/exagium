```hypothesis
Family: label-diff-linear (linear on raw + difference features)
Why: Anomalies are temporal (spikes, level shifts, frequency changes) which produce large signals in first/second differences. A linear model on 189 features (64 raw + 63 diff1 + 62 diff2) captures these while staying lightweight. The per-feature z-scoring handles varying sinusoid phases.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```
```python
"""label-diff-linear: linear model on raw bytes plus first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x3146444C ("LDF1" LE), uint32 F, uint32 C,
float32 mean[F], inv_sd[F], W[F*C] (row-major), bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x3146444C  # "LDF1" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    # raw (64), diff1 (63), diff2 (62) -> 189 features
    F = 189
    feats = np.empty((n, F), dtype=np.float64)
    feats[:, :64] = X
    # first differences
    feats[:, 64:127] = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)
    # second differences
    feats[:, 127:] = X[:, 2:].astype(np.int16) - 2 * X[:, 1:-1].astype(np.int16) + X[:, :-2].astype(np.int16)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X_bytes)  # (n, F)
    n, F = Z.shape

    rng = np.random.default_rng(SEED)
    # z-score per feature
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = (Z - mu) * inv_sd
    Z = Z.astype(np.float32)

    # linear softmax: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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

    # write weights
    out = struct.pack("<3I", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format: magic 0x3146444C, uint32 F, uint32 C,
 * float32 mean[F], inv_sd[F], W[F*C] (row-major), bias[C]. */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x3146444C) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t F = hd[1], C = hd[2];
    if (C != 2 || F != 189) { fprintf(stderr, "bad dimensions\n"); return 3; }
    size_t expected = 12 + 4 * F * 2 + 4 * F * C + 4 * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 12);
    const float *inv_sd = mean + F;
    const float *W = inv_sd + F;
    const float *bias = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *feat = malloc(sizeof(float) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw features
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first differences
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)((int)xi[j + 1] - (int)xi[j]);
        // second differences
        for (int j = 0; j < 62; j++) feat[127 + j] = (float)((int)xi[j + 2] - 2 * (int)xi[j + 1] + (int)xi[j]);

        // z-score and accumulate
        scores[0] = bias[0]; scores[1] = bias[1];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - mean[f]) * inv_sd[f];
            scores[0] += z * W[f * C + 0];
            scores[1] += z * W[f * C + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```