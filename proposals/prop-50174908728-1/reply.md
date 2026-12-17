```hypothesis
The anomaly types (spike, level shift, frequency change) strongly affect basic signal statistics.
A logistic regression on four handcrafted features (mean, std, range, zero-crossing rate) should detect
anomalies accurately with extremely low inference cost (~100 ops/item), beating label-linear's per-byte
table lookups in both speed and possibly accuracy due to inherent denoising. Failure would be dev accuracy
below label-linear or instruction count not substantially lower.
```
```python
"""label-stat-logreg: logistic regression on 4 global statistics of the 64-sample window.
Features: mean, std, range (max-min), zero-crossing count of dequantized signal.
Train: deterministic Adam (seed 1) on standardized features. Export: magic, n_feat, n_class,
feat_mean[4], feat_std[4], W[4][2], b[2] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 rounded -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.max() - x.min()
        # zero crossings
        zc = 0
        for j in range(63):
            if (x[j] >= 0 and x[j+1] < 0) or (x[j] < 0 and x[j+1] >= 0):
                zc += 1
        feats[i, 3] = zc
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = extract_features(X_bytes)  # (n, 4)
    n, d = Z.shape
    # standardize
    fmean = Z.mean(axis=0)
    fstd = Z.std(axis=0)
    fstd[fstd == 0] = 1.0
    Z = (Z - fmean) / fstd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, d, C, 0)  # last int reserved
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-stat-logreg inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x53544154), n_feat(4), n_class(2), reserved,
 *   feat_mean[4], feat_std[4], W[4][2], b[2] (all float32 LE). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 4 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)d * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 5);
    const float *fstd  = fmean + d;
    const float *W     = fstd + d;
    const float *b     = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize and compute features
        float sum = 0.0f, sum_sq = 0.0f, minv = 1e9f, maxv = -1e9f;
        float prev = 0.0f;
        int zc = 0;
        for (int j = 0; j < 64; j++) {
            float val = xi[j] * (8.0f / 255.0f) - 4.0f;
            sum += val;
            sum_sq += val * val;
            if (val < minv) minv = val;
            if (val > maxv) maxv = val;
            if (j > 0) {
                if ((prev >= 0 && val < 0) || (prev < 0 && val >= 0)) zc++;
            }
            prev = val;
        }
        float mean = sum / 64.0f;
        float variance = sum_sq / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 0);
        float range = maxv - minv;
        float feats[4] = {mean, std, range, (float)zc};

        // standardize
        for (int j = 0; j < 4; j++) feats[j] = (feats[j] - fmean[j]) / fstd[j];

        // linear classifier
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < 4; j++) {
            scores[0] += feats[j] * W[j * 2 + 0];
            scores[1] += feats[j] * W[j * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```