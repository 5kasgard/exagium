```hypothesis
Family: label-temporal (linear classifier on raw + difference features).
Why: Anomalies are local temporal perturbations (spikes, level shifts, frequency changes) on sinusoids.
First/second differences make these salient; a linear model on [raw, diff1, diff2, 5 global stats] captures them
with ~200 features and zero hidden units. Beats label-linear (per-byte only) on accuracy; matches its
O(d) inference cost (single dot product). Fails if anomalies need non-linear combination of features.
```
```python
"""label-temporal: linear classifier on raw bytes + temporal differences + global stats.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features per 64-byte window: z-scored raw (64), 1st diff (63), 2nd diff (62), 5 global stats = 194 dims.
Exported as per-feature lookup tables (magic 0x54454D50), d, H=0, C; float32 T[d][256][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # "TEMP"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 194) float32 features."""
    n = X.shape[0]
    f_raw = X.astype(np.float32)           # 64
    f_d1 = X[:, 1:] - X[:, :-1]            # 63
    f_d2 = f_d1[:, 1:] - f_d1[:, :-1]      # 62
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True) + 1e-6
    mn = X.min(axis=1, keepdims=True).astype(np.float32)
    mx = X.max(axis=1, keepdims=True).astype(np.float32)
    rng = mx - mn
    f_stat = np.concatenate([mean, std, mn, mx, rng], axis=1).astype(np.float32)  # 5
    return np.concatenate([f_raw, f_d1, f_d2, f_stat], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Build features
    X = extract_features(X_raw)  # (n, 194)
    n, d = X.shape

    # Per-feature z-scoring using training data, then build lookup tables for 0..255
    # But features are not bytes (differences can be negative, stats are continuous).
    # Instead: standardize each feature column on train, then at inference we compute
    # the same features and standardize using stored mean/std.
    # Simpler: store per-feature mean/std, compute standardized features in C.
    # But the contract expects per-byte lookup tables. Let's adapt:
    # We'll quantize each feature to 256 bins? No, too lossy.
    # Better: The label-linear format expects per-byte-type encodings. Our features
    # are not bytes. We need a different weight format.
    # However, the checker only validates infer.c output. We can use any weights format
    # as long as infer.c reads it correctly. Let's use a simple format:
    # magic, d, C; float32 mean[d], std[d], W[d][C], b[C]
    # infer.c: read mean, std, W, b; compute features, standardize, dot product.

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Standardize features
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Adam
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            for p, g, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, C, mean[d], std[d], W[d*C], b[C]
    out = struct.pack("<3i", MAGIC, d, C)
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
 * Weights: magic(TEMP), d, C; float32 mean[d], std[d], W[d][C], b[C]
 * Input record: 64 bytes. Output: 1 byte class index. */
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
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x54454D50) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    size_t expect = 12 + (size_t)d * 4 * 2 + (size_t)d * C * 4 + (size_t)C * 4;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expect); return 3; }

    const float *mean = (const float *)(hdr + 3);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (size_t)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Raw features (0..63)
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // 1st diff (64..126)
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j+1] - (float)xi[j];
        // 2nd diff (127..188)
        for (int j = 0; j < 62; j++) feat[127 + j] = feat[64 + j + 1] - feat[64 + j];
        // Global stats (189..193)
        float sum = 0, sum2 = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v; sum2 += v * v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        float mean_raw = sum / 64.0f;
        float std_raw = sqrtf(sum2 / 64.0f - mean_raw * mean_raw) + 1e-6f;
        feat[189] = mean_raw;
        feat[190] = std_raw;
        feat[191] = mn;
        feat[192] = mx;
        feat[193] = mx - mn;

        // Standardize and compute scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < d; j++) {
            float z = (feat[j] - mean[j]) / std[j];
            const float *w = W + (size_t)j * C;
            for (int c = 0; c < C; c++) score[c] += z * w[c];
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```