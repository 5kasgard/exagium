```hypothesis
Family: label-tdiff (Temporal Difference Linear). Anomalies in noisy sinusoids (spikes, level shifts, frequency changes) produce sharp signatures in first differences. This model learns per-position embeddings for both original bytes (64) and their quantized first differences (63), concatenated into a 127-dim feature vector, followed by a small ReLU layer (H=16). It adds only ~1 MB weights and 63 extra table lookups per item over label-linear. If dev accuracy does not exceed label-linear by >0.5%, the temporal-difference hypothesis fails for this quantization.
```
```python
"""Temporal Difference Linear for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: 64 original bytes + 63 first differences (quantized to 0..255 via +128 clip).
Per-position z-scored ordinal encoding -> linear/ReLU layer -> output.
Exported weights: magic 0x54444631, d, H, C; T_orig[d][256][W], T_diff[d-1][256][W], b1[W]; if H: W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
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
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    # Compute first differences, quantize to 0..255
    diff = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)  # (n, 63)
    diff_q = np.clip(diff + 128, 0, 255).astype(np.uint8)

    rng = np.random.default_rng(SEED)

    # Build per-position encodings: 64 orig + 63 diff = 127 positions
    enc_orig = []
    enc_diff = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc_orig.append(((np.arange(256) - mu) / sd)[:, None])  # (256, 1)
    for j in range(d - 1):
        v = diff_q[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc_diff.append(((np.arange(256) - mu) / sd)[:, None])

    # Concatenate features: (n, 127)
    Z_orig = np.concatenate([E[X[:, j]] for j, E in enumerate(enc_orig)], axis=1).astype(np.float32)
    Z_diff = np.concatenate([E[diff_q[:, j]] for j, E in enumerate(enc_diff)], axis=1).astype(np.float32)
    Z = np.concatenate([Z_orig, Z_diff], axis=1)
    n, k = Z.shape
    assert k == 127

    W = H if H else C
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export lookup tables split by original vs diff
    W1_orig = W1[:d]      # (64, W)
    W1_diff = W1[d:]      # (63, W)
    T_orig = []
    for j, E in enumerate(enc_orig):
        T_orig.append((E.astype(np.float32) @ W1_orig[j:j+1]).astype(np.float32))  # (256, W)
    T_diff = []
    for j, E in enumerate(enc_diff):
        T_diff.append((E.astype(np.float32) @ W1_diff[j:j+1]).astype(np.float32))  # (256, W)

    # Pack weights: magic, d, H, C; T_orig[d][256][W], T_diff[d-1][256][W], b1[W]; if H: W2, b2
    out = struct.pack("<4i", 0x54444631, d, H, C)
    out += np.stack(T_orig).astype("<f4").tobytes()
    out += np.stack(T_diff).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Temporal Difference Linear (label-tdiff): ./infer weights.bin in.rec N
 * Input: 64-byte records. Computes 63 first differences (quantized +128 clip).
 * Weights: magic 0x54444631, d=64, H, C=2; T_orig[d][256][W], T_diff[d-1][256][W], b1[W]; if H: W2[H][C], b2[C].
 * Output: one byte per record (class index 0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x54444631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (d != 64 || C != 2 || H < 0 || H > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L
        + 4L * (long)d * 256 * W           // T_orig
        + 4L * (long)(d - 1) * 256 * W     // T_diff
        + 4L * W                           // b1
        + (H ? (4L * (long)H * C + 4L * C) : 0); // W2, b2
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T_orig = (const float *)(hd + 4);
    const float *T_diff = T_orig + (long)d * 256 * W;
    const float *b1 = T_diff + (long)(d - 1) * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);
    if (!acc || !sc) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int w = 0; w < W; w++) acc[w] = b1[w];

        // Original bytes
        for (int j = 0; j < d; j++) {
            const float *t = T_orig + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        // First differences (quantized)
        for (int j = 0; j < d - 1; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j] + 128;
            if (diff < 0) diff = 0; else if (diff > 255) diff = 255;
            const float *t = T_diff + ((long)j * 256 + diff) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        const float *out_scores = acc;
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
            }
            out_scores = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out_scores[c] > out_scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```