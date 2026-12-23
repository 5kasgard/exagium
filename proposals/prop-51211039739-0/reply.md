```hypothesis
Family: label-diff (linear on bytes + first/second differences). Anomalies (spikes, level shifts, frequency changes) create sharp signatures in Δx and Δ²x that a linear model on raw bytes misses. Adding 128 difference features (3×64) costs ~3× FLOPs but should lift accuracy well above label-linear. If dev accuracy ≤ label-linear, the temporal structure isn't linearly separable in difference space.
```
```python
"""label-diff: linear model on [x, Δx, Δ²x] for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x44494644, d=64, H=0, C=2, nfeat=192; float32 mean[nfeat], std[nfeat], W[nfeat,C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494644  # "DIFD"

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
    d = X.shape[1]  # 64
    assert d == 64

    # Features: original (64), first diff (64), second diff (64) = 192
    Xf = X.astype(np.float32)
    diff1 = np.diff(Xf, axis=1, prepend=Xf[:, :1])
    diff2 = np.diff(diff1, axis=1, prepend=diff1[:, :1])
    feats = np.concatenate([Xf, diff1, diff2], axis=1)  # (n, 192)
    nfeat = feats.shape[1]
    assert nfeat == 192

    # Standardize per feature
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0
    Z = (feats - mean) / std

    rng = np.random.default_rng(SEED)
    # Logistic regression (H=0)
    W = np.zeros((nfeat, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))
    for _ in range(epochs):
        order = rng.permutation(X.shape[0])
        for s in range(0, X.shape[0], BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    out = struct.pack("<5i", MAGIC, d, 0, C, nfeat)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-diff infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: [x, Δx, Δ²x] (192 dims), standardized, linear + softmax.
 * Output: one byte per record (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x44494644) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], nfeat = hd[4];
    if (d != 64 || H != 0 || C != 2 || nfeat != 192) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L + 4L * (2L * nfeat + (long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + nfeat;
    const float *W    = std + nfeat;
    const float *b    = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[192], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // x[0..63]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // diff1[0..63]: diff1[0]=0, diff1[j]=xf[j]-xf[j-1]
        float diff1[64];
        diff1[0] = 0.0f;
        for (int j = 1; j < 64; j++) diff1[j] = xf[j] - xf[j-1];

        // diff2[0..63]: diff2[0]=diff2[1]=0, diff2[j]=diff1[j]-diff1[j-1]
        float diff2[64];
        diff2[0] = 0.0f; diff2[1] = 0.0f;
        for (int j = 2; j < 64; j++) diff2[j] = diff1[j] - diff1[j-1];

        // Pack features and normalize
        for (int j = 0; j < 64; j++) {
            feat[j] = (xf[j] - mean[j]) / std[j];
            feat[64 + j] = (diff1[j] - mean[64 + j]) / std[64 + j];
            feat[128 + j] = (diff2[j] - mean[128 + j]) / std[128 + j];
        }

        // Linear scores
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 192; f++) {
            float v = feat[f];
            score[0] += v * W[(long)f * 2 + 0];
            score[1] += v * W[(long)f * 2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```