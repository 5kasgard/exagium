```hypothesis
The anomaly task injects spikes, level shifts, and frequency changes into noisy sinusoids. These anomalies manifest as sharp local deviations in the first and second differences of the time series. A linear model on raw bytes alone (label-linear) cannot easily capture such differential patterns. By augmenting the feature set with per-position z-scored first differences, second differences, and a handful of global statistics (mean, std, min, max, max absolute differences, zero-crossing counts), a linear classifier should detect these anomalies more accurately. The feature dimension grows only ~3x (197 vs 64), keeping inference fast. If dev accuracy does not exceed label-linear, the raw bytes already contain sufficient linearly separable information or the added features introduce noise without benefit.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # "DIFL"
GLOBAL_FEAT_COUNT = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, d) uint8
    n, d = X_bytes.shape
    X = dequantize(X_bytes)  # (n, d) float32
    # Raw features: just X
    # First differences: d-1
    diff1 = X[:, 1:] - X[:, :-1]
    # Second differences: d-2
    diff2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    # Global features
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    minv = X.min(axis=1)
    maxv = X.max(axis=1)
    max_abs_diff1 = np.abs(diff1).max(axis=1)
    max_abs_diff2 = np.abs(diff2).max(axis=1)
    # Zero crossings in diff1 and diff2
    sign_diff1 = np.sign(diff1)
    zc_diff1 = ((sign_diff1[:, 1:] * sign_diff1[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    sign_diff2 = np.sign(diff2)
    zc_diff2 = ((sign_diff2[:, 1:] * sign_diff2[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    global_feats = np.column_stack([mean, std, minv, maxv, max_abs_diff1, max_abs_diff2, zc_diff1, zc_diff2])
    # Concatenate all features: raw (d), diff1 (d-1), diff2 (d-2), global (8)
    feats = np.concatenate([X, diff1, diff2, global_feats], axis=1)
    return feats.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    train_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Compute features
    feats = compute_features(train_bytes)  # (n, F)
    n, F = feats.shape

    # Compute per-feature mean and std on training set
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    # Normalize
    Z = (feats - feat_mean) / feat_std

    # Linear model: W (F, C), b (C)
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
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save weights
    # Header: magic, d, F, C
    header = struct.pack("<4i", MAGIC, d, F, C)
    # mean[F], std[F], W[F*C], b[C]
    out = header + feat_mean.astype("<f4").tobytes() + feat_std.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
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
    if (hd[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(wb + 16);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    float *X = malloc(sizeof(float) * d);
    float *diff1 = malloc(sizeof(float) * (d - 1));
    float *diff2 = malloc(sizeof(float) * (d - 2));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize
        for (int j = 0; j < d; j++) {
            X[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Raw features
        for (int j = 0; j < d; j++) {
            features[j] = (X[j] - feat_mean[j]) / feat_std[j];
        }

        // First differences
        for (int j = 0; j < d - 1; j++) {
            diff1[j] = X[j + 1] - X[j];
            features[d + j] = (diff1[j] - feat_mean[d + j]) / feat_std[d + j];
        }

        // Second differences
        for (int j = 0; j < d - 2; j++) {
            diff2[j] = X[j + 2] - 2.0f * X[j + 1] + X[j];
            features[d + (d - 1) + j] = (diff2[j] - feat_mean[d + (d - 1) + j]) / feat_std[d + (d - 1) + j];
        }

        // Global features
        float mean = 0, std = 0, minv = X[0], maxv = X[0];
        for (int j = 0; j < d; j++) {
            mean += X[j];
            if (X[j] < minv) minv = X[j];
            if (X[j] > maxv) maxv = X[j];
        }
        mean /= d;
        for (int j = 0; j < d; j++) {
            float diff = X[j] - mean;
            std += diff * diff;
        }
        std = sqrtf(std / d);

        float max_abs_diff1 = 0;
        for (int j = 0; j < d - 1; j++) {
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
        }
        float max_abs_diff2 = 0;
        for (int j = 0; j < d - 2; j++) {
            float ad = fabsf(diff2[j]);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }
        int zc_diff1 = 0;
        for (int j = 1; j < d - 1; j++) {
            if ((diff1[j] > 0 && diff1[j - 1] < 0) || (diff1[j] < 0 && diff1[j - 1] > 0))
                zc_diff1++;
        }
        int zc_diff2 = 0;
        for (int j = 1; j < d - 2; j++) {
            if ((diff2[j] > 0 && diff2[j - 1] < 0) || (diff2[j] < 0 && diff2[j - 1] > 0))
                zc_diff2++;
        }

        float global_feats[8] = {mean, std, minv, maxv, max_abs_diff1, max_abs_diff2, (float)zc_diff1, (float)zc_diff2};
        int global_start = d + (d - 1) + (d - 2);
        for (int g = 0; g < 8; g++) {
            features[global_start + g] = (global_feats[g] - feat_mean[global_start + g]) / feat_std[global_start + g];
        }

        // Compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float val = features[f];
            for (int c = 0; c < C; c++) {
                scores[c] += val * W[(long)f * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb);
    if (x) free(x);
    free(features);
    free(scores);
    free(X);
    free(diff1);
    free(diff2);
    return 0;
}
```