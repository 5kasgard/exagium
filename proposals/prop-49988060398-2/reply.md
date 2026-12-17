```hypothesis
Family: label-diff (linear on original + first-difference features).
Why: Anomalies are temporal (spikes, level shifts, frequency changes) — first differences turn spikes into large outliers, level shifts into sustained offsets, and frequency changes into altered oscillation patterns. A linear model on [x_t, x_t - x_{t-1}] captures these with minimal extra compute.
Failure signal: Dev accuracy ≤ label-linear, or inference cost > 2× label-linear.
```
```python
"""label-diff: Linear model on per-position z-scored original bytes and first differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x44494644, d=64, H=0, C=2, n_feat=127 (64 orig + 63 diff),
float32 mean[127], std[127], W[127][2], b[2] (all little-endian)."""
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
    d = X.shape[1]          # 64
    n = X.shape[0]          # 4000
    rng = np.random.default_rng(SEED)

    # Build features: original (64) + first differences (63) = 127
    Xf = X.astype(np.float64)
    diff = Xf[:, 1:] - Xf[:, :-1]           # (n, 63)
    Z = np.concatenate([Xf, diff], axis=1)  # (n, 127)

    # Per-feature z-scoring on training data
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Zn = ((Z - mu) / sd).astype(np.float32)  # (n, 127)
    k = Zn.shape[1]  # 127

    # Logistic regression (no hidden layer)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)  # (batch, C)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Serialize weights
    # header: magic, d, H=0, C, n_feat
    hdr = struct.pack("<5i", MAGIC, d, 0, C, k)
    # mean[127], std[127], W[127][2], b[2] all float32 little-endian
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-diff infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x44494644, d=64, H=0, C=2, n_feat=127;
 * float32 mean[127], std[127], W[127][2], b[2] (little-endian). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x44494644) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], n_feat = hd[4];
    if (d != 64 || H != 0 || C != 2 || n_feat != 127) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (127 * 2 + 127 * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + 127;
    const float *W    = std  + 127;
    const float *b    = W    + 127 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[127];
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // original 64 features (z-scored)
        for (int j = 0; j < 64; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        // 63 first differences (z-scored)
        for (int j = 0; j < 63; j++) {
            float diff = (float)xi[j + 1] - (float)xi[j];
            int idx = 64 + j;
            feat[idx] = (diff - mean[idx]) / std[idx];
        }

        // Linear classification
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 127; f++) {
            float v = feat[f];
            score[0] += v * W[f * 2 + 0];
            score[1] += v * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```