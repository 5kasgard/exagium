```hypothesis
The family "label-stat-linear" computes 10 temporal statistics per 64-sample window (mean, std, min, max, first/second difference extremes and energies) and applies a linear classifier. This captures anomaly signatures (spikes, level shifts, frequency changes) better than per-byte linear models, while adding only ~100 FLOPs per item. If dev accuracy does not exceed label-linear by at least 1%, the features are insufficient.
```
```python
"""label-stat-linear: linear classifier on 10 handcrafted temporal statistics.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
FEATURE_NAMES = ["mean", "std", "max", "min", "max_d1", "min_d1", "max_d2", "min_d2", "energy_d1", "energy_d2"]
F = len(FEATURE_NAMES)  # 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 10) float32 features."""
    # Dequantize to approximate original [-4, 4] range
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)
    n = x.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    # 1-4: mean, std, max, min
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.max(axis=1)
    feats[:, 3] = x.min(axis=1)
    # First differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    feats[:, 4] = d1.max(axis=1)
    feats[:, 5] = d1.min(axis=1)
    feats[:, 8] = (d1 * d1).sum(axis=1)
    # Second differences
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]  # (n, 62)
    feats[:, 6] = d2.max(axis=1)
    feats[:, 7] = d2.min(axis=1)
    feats[:, 9] = (d2 * d2).sum(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    Z = extract_features(X_bytes)  # (n, F)
    n, _ = Z.shape

    # Z-score each feature
    mu = Z.mean(axis=0)
    sigma = Z.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (Z - mu) / sigma  # (n, F)

    # Linear logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin: MAGIC, F, C, then mu[F], sigma[F], W[F*C], b[C] (all float32 little-endian)
    out = struct.pack("<iii", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-stat-linear infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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

/* Compute 10 features from 64 uint8 samples. */
static void compute_features(const unsigned char *buf, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (buf[i] / 255.0f) * 8.0f - 4.0f;
    }
    // 0: mean, 1: std, 2: max, 3: min
    float sum = 0.0f, maxv = x[0], minv = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    float mean = sum / 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;

    // First differences
    float max_d1 = -1e9f, min_d1 = 1e9f, energy_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = x[i+1] - x[i];
        if (d > max_d1) max_d1 = d;
        if (d < min_d1) min_d1 = d;
        energy_d1 += d * d;
    }
    feat[4] = max_d1;
    feat[5] = min_d1;
    feat[8] = energy_d1;

    // Second differences
    float max_d2 = -1e9f, min_d2 = 1e9f, energy_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = x[i+2] - 2.0f * x[i+1] + x[i];
        if (d > max_d2) max_d2 = d;
        if (d < min_d2) min_d2 = d;
        energy_d2 += d * d;
    }
    feat[6] = max_d2;
    feat[7] = min_d2;
    feat[9] = energy_d2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sigma = mu + F;
    const float *W = sigma + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // Normalize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - mu[f]) / sigma[f];
        }
        // Linear scores
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < F; f++) {
            score[0] += feat[f] * W[f * C + 0];
            score[1] += feat[f] * W[f * C + 1];
        }
        out_byte = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```