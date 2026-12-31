```hypothesis
Family: label-temporal-linear. Adds first and second differences to raw samples (189 features total) capturing spikes, level shifts, and frequency changes that per-position z-scoring misses. A dense linear model on these features should beat label-linear on this temporal anomaly task. Failure: if anomalies are purely spectral without local transients, differences add noise; dev accuracy not exceeding label-linear would show this.
```
```python
"""label-temporal-linear: linear model on raw + diff1 + diff2 features for temporal anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54454D31, d_raw=64, d_feat=189, C; float32 mean[189], std[189], W[189][C], b[C]."""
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
    C = card["classes"]
    n = X.shape[0]
    assert X.shape[1] == 64

    # Build features: raw (64), diff1 (63), diff2 (62) = 189
    Xf = X.astype(np.float32)
    d1 = np.diff(Xf, axis=1)           # (n, 63)
    d2 = np.diff(d1, axis=1)           # (n, 62)
    feat = np.concatenate([Xf, d1, d2], axis=1)  # (n, 189)
    d_feat = feat.shape[1]

    # Standardize per feature
    mu = feat.mean(axis=0)
    sd = feat.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((feat - mu) / sd).astype(np.float32)

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d_feat, C)) * math.sqrt(6.0 / d_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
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

    # Export
    magic = 0x54454D31  # 'TEM1'
    out = struct.pack("<4i", magic, 64, d_feat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal-linear infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: raw[64], diff1[63], diff2[62] = 189.
 * Weights: magic, d_raw, d_feat, C; float32 mean[d_feat], std[d_feat], W[d_feat][C], b[C].
 * Output: one byte class per record (argmax, first max wins). */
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
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_raw = hd[1], d_feat = hd[2], C = hd[3];
    if (d_raw != 64 || d_feat != 189 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d_feat + (long)d_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d_feat;
    const float *W    = std  + d_feat;
    const float *b    = W    + (long)d_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d_feat);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_raw) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_raw); return 3; }

        // raw features (0..63)
        for (int j = 0; j < 64; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        // diff1 features (64..126)
        for (int j = 0; j < 63; j++) {
            float diff = (float)xi[j+1] - (float)xi[j];
            int idx = 64 + j;
            feat[idx] = (diff - mean[idx]) / std[idx];
        }
        // diff2 features (127..188)
        for (int j = 0; j < 62; j++) {
            float diff2 = (float)xi[j+2] - 2.0f * (float)xi[j+1] + (float)xi[j];
            int idx = 127 + j;
            feat[idx] = (diff2 - mean[idx]) / std[idx];
        }

        // scores = feat @ W + b
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < d_feat; f++) {
            float v = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) score[c] += v * wf[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```