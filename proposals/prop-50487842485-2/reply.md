```hypothesis
Family: label-temporal (linear on per-byte + difference features). Anomalies are temporal patterns: spikes create large 1st differences, level shifts create 1st/2nd difference edges, frequency changes alter difference distributions. A linear model on raw bytes misses these; adding 1st/2nd differences (125 features) + 4 global stats captures them. Failure: dev accuracy ≤ label-linear or inference > 2× label-linear cost.
```
```python
"""label-temporal: linear classifier on per-byte + temporal features for anomaly detection.
Features: 64 raw bytes (z-scored/pos), 63 1st diffs (z-scored/pos), 62 2nd diffs (z-scored/pos),
4 global stats (mean, std, min, max z-scored). Total 193 features. Linear softmax, Adam.
Export: magic 0x54454D31, n_feat, n_class; float32 mean[n_feat], std[n_feat], W[n_feat][C], b[C]."""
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


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, 193) float32 features."""
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = []

    # 64 raw bytes
    feats.append(Xf)

    # 63 first differences
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats.append(diff1)

    # 62 second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)

    # 4 global stats
    mean = Xf.mean(axis=1, keepdims=True)
    std = Xf.std(axis=1, keepdims=True)
    mn = Xf.min(axis=1, keepdims=True)
    mx = Xf.max(axis=1, keepdims=True)
    feats.append(mean)
    feats.append(std)
    feats.append(mn)
    feats.append(mx)

    Z = np.concatenate(feats, axis=1).astype(np.float32)  # (n, 193)
    return Z


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X)
    n, n_feat = Z.shape

    # Normalize each feature (z-score)
    rng = np.random.default_rng(SEED)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z_norm = ((Z - mu) / sd).astype(np.float32)

    # Linear model: W[n_feat, C], b[C]
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # magic, n_feat, C, then mean[n_feat], std[n_feat], W[n_feat*C], b[C]
    out = struct.pack("<3i", 0x54454D31, n_feat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Features: 64 raw, 63 diff1, 62 diff2, 4 global = 193.
 * Weights: magic 0x54454D31, n_feat, n_class; float32 mean[n_feat], std[n_feat], W[n_feat][C], b[C]. */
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
    if (nw < 12 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 193 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 12 + (size_t)n_feat * 2 * 4 + (size_t)n_feat * C * 4 + (size_t)C * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + n_feat;
    const float *W = std + n_feat;
    const float *b = W + (size_t)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // 64 raw
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // 63 diff1
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        // 62 diff2
        for (int j = 0; j < 62; j++) feat[127 + j] = feat[64 + j + 1] - feat[64 + j];
        // 4 global
        float sum = 0.0f, sumsq = 0.0f, mn = 255.0f, mx = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = feat[j];
            sum += v; sumsq += v * v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        feat[189] = sum / 64.0f;
        feat[190] = sqrtf(sumsq / 64.0f - feat[189] * feat[189]);
        feat[191] = mn;
        feat[192] = mx;

        // Normalize and classify
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float z = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) sc[c] += z * W[(size_t)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```