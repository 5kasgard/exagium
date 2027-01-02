```hypothesis
Family: label-feat-linear. A linear classifier on 12 handcrafted features (mean, std, max, min of the window and its first/second differences). Anomalies (spike, level shift, frequency change) manifest strongly in these statistics, so a linear model on them should beat raw-byte linear regression. If dev accuracy does not exceed label-linear, the feature set is insufficient for this task.
```
```python
"""label-feat-linear: linear classifier on handcrafted features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Features per 64-byte window: mean, std, max, min of samples, and of first and second differences (12 features).
Training: logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs up to 100 or 600k samples).
Weights format: magic 0x46454C31, d=12, C=2; float32 mean[12], std[12], W[12*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # 'FEL1'
FEATURE_COUNT = 12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    """X: (n, 64) uint8 -> (n, 12) float32"""
    n = X.shape[0]
    f = np.zeros((n, FEATURE_COUNT), dtype=np.float32)
    x = X.astype(np.float32)
    # original
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.max(axis=1)
    f[:, 3] = x.min(axis=1)
    # first difference
    d1 = x[:, 1:] - x[:, :-1]
    f[:, 4] = d1.mean(axis=1)
    f[:, 5] = d1.std(axis=1)
    f[:, 6] = d1.max(axis=1)
    f[:, 7] = d1.min(axis=1)
    # second difference
    d2 = d1[:, 1:] - d1[:, :-1]
    f[:, 8] = d2.mean(axis=1)
    f[:, 9] = d2.std(axis=1)
    f[:, 10] = d2.max(axis=1)
    f[:, 11] = d2.min(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    F = compute_features(X_bytes)
    n, d = F.shape
    assert d == FEATURE_COUNT

    # Normalize features
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    Z = ((F - mean) / std).astype(np.float32)

    # Logistic regression (linear)
    rng = np.random.default_rng(SEED)
    W = np.zeros((d, C), np.float32)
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

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for p, gr in zip(params, [grad_W, grad_b]):
                m, v = state[params.index(p)]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<3i", MAGIC, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic 0x46454C31, int32 d=12, C=2; float32 mean[12], std[12], W[12*C], b[C]. */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x46454C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 12 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (d + d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float samples[64];
        for (int j = 0; j < 64; j++) samples[j] = (float)xi[j];

        // Feature 0-3: mean, std, max, min of samples
        float sum = 0.0f, maxv = samples[0], minv = samples[0];
        for (int j = 0; j < 64; j++) {
            sum += samples[j];
            if (samples[j] > maxv) maxv = samples[j];
            if (samples[j] < minv) minv = samples[j];
        }
        float mean_s = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = samples[j] - mean_s; var += d * d; }
        float std_s = sqrtf(var / 64.0f);
        feat[0] = mean_s; feat[1] = std_s; feat[2] = maxv; feat[3] = minv;

        // First differences (63)
        float d1[63];
        sum = 0.0f; maxv = d1[0] = samples[1] - samples[0]; minv = d1[0];
        for (int j = 1; j < 63; j++) {
            d1[j] = samples[j+1] - samples[j];
            sum += d1[j];
            if (d1[j] > maxv) maxv = d1[j];
            if (d1[j] < minv) minv = d1[j];
        }
        sum += d1[0];
        float mean_d1 = sum / 63.0f;
        var = 0.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var += d * d; }
        float std_d1 = sqrtf(var / 63.0f);
        feat[4] = mean_d1; feat[5] = std_d1; feat[6] = maxv; feat[7] = minv;

        // Second differences (62)
        float d2[62];
        sum = 0.0f; maxv = d2[0] = d1[1] - d1[0]; minv = d2[0];
        for (int j = 1; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            sum += d2[j];
            if (d2[j] > maxv) maxv = d2[j];
            if (d2[j] < minv) minv = d2[j];
        }
        sum += d2[0];
        float mean_d2 = sum / 62.0f;
        var = 0.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mean_d2; var += d * d; }
        float std_d2 = sqrtf(var / 62.0f);
        feat[8] = mean_d2; feat[9] = std_d2; feat[10] = maxv; feat[11] = minv;

        // Normalize and classify
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float f = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) scores[c] += f * W[(long)j * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```