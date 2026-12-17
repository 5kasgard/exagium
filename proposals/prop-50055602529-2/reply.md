```hypothesis
Family: label-temporal (linear on engineered temporal features).
Why: The anomaly task injects spikes, level shifts, and frequency changes into noisy sinusoids. These are temporal patterns (sudden large differences, sustained offsets, changed oscillation periods) that a per-byte linear model cannot capture well. Adding first/second differences and absolute differences as features gives the linear classifier direct access to these signatures. Inference cost remains low: ~252 features × 2 classes = 504 multiply-adds per item, plus simple arithmetic for feature extraction.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies are either not well represented by these differences or the linear model on raw bytes already saturates the task.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # "TEM1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    """X: (n, 64) uint8 -> (n, 252) float32"""
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = []
    # 1. Raw bytes (64)
    feats.append(Xf)
    # 2. First differences (63)
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats.append(diff1)
    # 3. Absolute first differences (63)
    feats.append(np.abs(diff1))
    # 4. Second differences (62)
    diff2 = Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2]
    feats.append(diff2)
    return np.concatenate(feats, axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64

    F_raw = compute_features(X_bytes)
    n, F = F_raw.shape
    assert F == 252

    mean = F_raw.mean(axis=0).astype(np.float32)
    std = F_raw.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    Z = ((F_raw - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            g = softmax_grad(S, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<5i", MAGIC, d, 0, C, F)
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], F = hd[4];
    if (C != 2 || H != 0 || d != 64 || F != 252) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < 64; j++) features[j] = (float)xi[j];
        for (int j = 1; j < 64; j++) features[64 + j - 1] = (float)xi[j] - (float)xi[j-1];
        for (int j = 1; j < 64; j++) features[127 + j - 1] = fabsf((float)xi[j] - (float)xi[j-1]);
        for (int j = 2; j < 64; j++) features[190 + j - 2] = (float)xi[j] - 2.0f*(float)xi[j-1] + (float)xi[j-2];

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float val = (features[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) scores[c] += val * W[(long)f * C + c];
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```