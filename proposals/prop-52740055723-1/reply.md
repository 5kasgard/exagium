```hypothesis
Family: label-diff (linear on raw + first-difference features). The anomalies are spike (±8σ), level shift (+6σ), and frequency change — all produce large local differences or sustained difference patterns that raw positional features miss. A linear model on 127 features (64 raw + 63 diffs) with per-feature z-scoring should capture these with far fewer parameters than label-linear's per-position lookup tables. If dev accuracy does not exceed label-linear, the anomalies are either already linearly separable in the raw space or require non-linear temporal interactions.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4C464944  # 'DIFL' little-endian
FEAT_DIM = 127      # 64 raw + 63 first differences
CLASSES = 2

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Features: raw bytes (0..255) + first differences
    Xf = X.astype(np.float32)
    diff = Xf[:, 1:] - Xf[:, :-1]
    Z = np.concatenate([Xf, diff], axis=1)           # (n, 127)

    # Per-feature z-scoring
    mean = Z.mean(axis=0)
    std  = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    # Logistic regression (Adam, L2 on weights)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (FEAT_DIM, CLASSES)) * math.sqrt(6.0 / FEAT_DIM)).astype(np.float32)
    b = np.zeros(CLASSES, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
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
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save: magic, d, H=0, C, mean[127], std[127], W[127][2], b[2]
    out = struct.pack("<4i", MAGIC, d, 0, CLASSES)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C464944) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 0 || C != 2) { fprintf(stderr, "bad header\n"); return 3; }
    const int FEAT_DIM = 127;
    long expected = 16L + (long)FEAT_DIM * 2 * sizeof(float) + (long)FEAT_DIM * C * sizeof(float) + (long)C * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + FEAT_DIM;
    const float *W    = std  + FEAT_DIM;
    const float *b    = W    + (long)FEAT_DIM * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat   = malloc(sizeof(float) * FEAT_DIM);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) feat[j] = (float)xi[j];
        for (int j = 0; j < d - 1; j++) feat[d + j] = (float)xi[j + 1] - (float)xi[j];

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < FEAT_DIM; f++) {
            float val = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) scores[c] += val * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```