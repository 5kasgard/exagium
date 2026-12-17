```hypothesis
Family: label-diff-linear. Adds 1st/2nd temporal differences as features (192 total) before a linear
classifier. Anomalies (spikes, level shifts, frequency changes) manifest strongly in derivatives.
Expects >1% dev accuracy gain over label-linear. If gain ≤0.5%, hypothesis fails.
```
```python
"""label-diff-linear: 192 features (64 raw + 63 1st-diff + 64 2nd-diff) + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Exports mean,std,W,b as float32."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # "DIFL"
D_IN = 64
D_FEAT = 192  # 64 raw + 63 diff1 + 64 diff2 (diff2[0]=0, diff2[1]=x1-x0)
C = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    F = np.zeros((n, D_FEAT), dtype=np.float32)
    F[:, :64] = X  # raw
    # 1st diff: f[64+t] = x[t] - x[t-1] for t>=1, f[64]=0
    F[:, 65:128] = X[:, 1:].astype(np.float32) - X[:, :-1].astype(np.float32)
    # 2nd diff: f[128]=0, f[129]=x1-x0, f[130+t]=x[t+2]-2x[t+1]+x[t]
    F[:, 129] = X[:, 1].astype(np.float32) - X[:, 0].astype(np.float32)
    F[:, 130:] = (X[:, 2:].astype(np.float32)
                  - 2 * X[:, 1:-1].astype(np.float32)
                  + X[:, :-2].astype(np.float32))
    return F


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D_IN and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D_IN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    F = extract_features(X)  # (n, 192)
    n, d = F.shape
    assert d == D_FEAT

    rng = np.random.default_rng(SEED)
    # Standardize per feature
    mu = F.mean(axis=0).astype(np.float32)
    sd = F.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    # Linear weights
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, H=0, C, mean[d], std[d], W[d*C], b[C]
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += mu.tobytes() + sd.tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Features: 64 raw, 63 1st-diff, 64 2nd-diff (192 total). Linear classifier.
 * Weights: magic 0x4449464C, d=192, H=0, C=2, mean[192], std[192], W[192*2], b[2] (all float32 LE). */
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
    if (nw < 16 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 192 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        acc[0] = b[0]; acc[1] = b[1];

        // raw features 0..63
        for (int f = 0; f < 64; f++) {
            float z = (xi[f] - mean[f]) / std[f];
            acc[0] += z * W[f * 2 + 0];
            acc[1] += z * W[f * 2 + 1];
        }
        // 1st diff features 64..126 (f=64 is 0, f=65..127 correspond to t=1..63)
        // f=64: diff=0
        float z = (0.0f - mean[64]) / std[64];
        acc[0] += z * W[64 * 2 + 0];
        acc[1] += z * W[64 * 2 + 1];
        for (int t = 1; t < 64; t++) {
            int diff = xi[t] - xi[t - 1];
            int f = 64 + t;
            z = (diff - mean[f]) / std[f];
            acc[0] += z * W[f * 2 + 0];
            acc[1] += z * W[f * 2 + 1];
        }
        // 2nd diff features 128..191
        // f=128: diff=0
        z = (0.0f - mean[128]) / std[128];
        acc[0] += z * W[128 * 2 + 0];
        acc[1] += z * W[128 * 2 + 1];
        // f=129: x1-x0
        diff = xi[1] - xi[0];
        z = (diff - mean[129]) / std[129];
        acc[0] += z * W[129 * 2 + 0];
        acc[1] += z * W[129 * 2 + 1];
        for (int t = 2; t < 64; t++) {
            int diff2 = xi[t] - 2 * xi[t - 1] + xi[t - 2];
            int f = 128 + t;
            z = (diff2 - mean[f]) / std[f];
            acc[0] += z * W[f * 2 + 0];
            acc[1] += z * W[f * 2 + 1];
        }

        unsigned char best = (acc[1] > acc[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```