```hypothesis
Family: label-temporal-linear — a linear classifier on engineered temporal features (raw samples, first/second differences, global stats). Anomalies (spikes, level shifts, frequency changes) produce sharp signatures in difference features that per-byte linear models miss. With ~193 features vs 16K table entries, it should be both more accurate and faster. Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-temporal-linear: linear model on temporal features for anomaly detection.
Features per 64-byte window: 64 raw, 63 first diff, 62 second diff, 4 global (mean, std, max, min) = 193.
Per-feature z-score normalization folded into weights for fast inference.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # 'TEM1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 193) float32 features"""
    n = X.shape[0]
    f = np.empty((n, 193), dtype=np.float32)
    # raw (0-63)
    f[:, :64] = X.astype(np.float32)
    # first diff (64-126)
    f[:, 64:127] = X[:, 1:].astype(np.float32) - X[:, :-1].astype(np.float32)
    # second diff (127-188)
    f[:, 127:189] = (X[:, 2:].astype(np.float32) - 2 * X[:, 1:-1].astype(np.float32) + X[:, :-2].astype(np.float32))
    # global stats (189-192)
    f[:, 189] = X.mean(axis=1, dtype=np.float32)
    f[:, 190] = X.std(axis=1, dtype=np.float32)
    f[:, 191] = X.max(axis=1, dtype=np.float32) - X.min(axis=1, dtype=np.float32)
    f[:, 192] = (X[:, 1:] * X[:, :-1]).mean(axis=1, dtype=np.float32)  # lag-1 autocorr proxy
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, 193)
    n, F = Z.shape

    # Per-feature z-score normalization (compute on full train set)
    mu = Z.mean(axis=0, dtype=np.float64)
    sigma = Z.std(axis=0, dtype=np.float64)
    sigma[sigma == 0] = 1.0
    Z_norm = ((Z - mu) / sigma).astype(np.float32)

    # Fold normalization into weights: w' = w/sigma, b' = b - sum(w*mu/sigma)
    # But we'll train on normalized features and fold at export.

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Fold normalization into weights for inference: score = (x-mu)/sigma @ W + b = x @ (W/sigma) + (b - mu @ (W/sigma))
    W_folded = (W / sigma.astype(np.float32)[:, None]).astype(np.float32)
    b_folded = (b - mu.astype(np.float32) @ W_folded).astype(np.float32)

    # Export: magic, F, C, W_folded[F*C], b_folded[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += W_folded.astype("<f4").tobytes()
    out += b_folded.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal-linear inference: ./infer weights.bin in.rec N
 * Linear model on 193 temporal features (raw, 1st diff, 2nd diff, 4 globals).
 * Weights file: magic(TEM1), F, C, W[F*C] float32, b[C] float32 (normalization folded in). */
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
    if (nw < 12 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C < 1 || C > 256 || F != 193 || nw != 12 + 4L * ((long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3), *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float feat[193], score[2];  // C=2 for this task
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw (0-63)
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first diff (64-126)
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        // second diff (127-188)
        for (int j = 0; j < 62; j++) feat[127 + j] = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];
        // global stats (189-192)
        float sum = 0.0f, sum2 = 0.0f, maxv = -1e9f, minv = 1e9f, ac = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v; sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        feat[189] = sum / 64.0f;
        feat[190] = sqrtf(fmaxf(0.0f, sum2 / 64.0f - feat[189] * feat[189]));
        feat[191] = maxv - minv;
        for (int j = 0; j < 63; j++) ac += (float)xi[j] * (float)xi[j + 1];
        feat[192] = ac / 63.0f;

        // scores = feat @ W + b
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float w0 = W[(long)f * C + 0];
            float w1 = W[(long)f * C + 1];
            score[0] += feat[f] * w0;
            score[1] += feat[f] * w1;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```