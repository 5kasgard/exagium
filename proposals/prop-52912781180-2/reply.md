```hypothesis
Family: ts_feat_logreg -- time-series feature extraction + logistic regression.
Why: Raw bytes ignore temporal structure; anomalies (spikes, level shifts, freq changes) are visible in differences, local stats, and global shape. Hand-crafted features (raw, 1st/2nd diffs, robust globals) capture these with ~120 dims. A linear head on normalized features is extremely fast at inference and should beat label-linear (0.9695) by exploiting temporal patterns, approaching anofeat (0.9815) at lower cost.
Failure signal: Dev accuracy <= 0.970 or inference cost > 20k instructions/item.
```
```python
"""ts_feat_logreg: time-series feature extraction + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Features per 64-byte window (122 dims):
  - 64 raw bytes (per-position z-scored)
  - 32 1st differences at stride 2 (per-position z-scored)
  - 16 2nd differences at stride 4 (per-position z-scored)
  - 10 global stats (global z-scored): mean, std, min, max, median, IQR,
    zero-cross rate, peak count, max|diff1|, energy
Logistic regression trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights format (little-endian):
  magic(0x5453464C), d=64, n_feat=122, C=2
  raw_mean[64], raw_std[64], diff1_mean[32], diff1_std[32], diff2_mean[16], diff2_std[16]
  glob_mean[10], glob_std[10]
  W[n_feat][C], b[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # "TSFL"
D = 64
N_DIFF1 = 32  # stride 2: indices 0,2,...,62
N_DIFF2 = 16  # stride 4: indices 0,4,...,60
N_GLOB = 10
N_FEAT = D + N_DIFF1 + N_DIFF2 + N_GLOB  # 122
C = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 122) float32 features (unnormalized)"""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)  # work in byte space [0,255]
    feats = np.empty((n, N_FEAT), dtype=np.float32)

    # Raw (64)
    feats[:, :D] = X

    # 1st differences at stride 2 (32)
    # diff1[i] = X[:, 2*i+1] - X[:, 2*i] for i=0..31
    for i in range(N_DIFF1):
        feats[:, D + i] = X[:, 2*i + 1] - X[:, 2*i]

    # 2nd differences at stride 4 (16)
    # diff2[i] = X[:, 4*i+2] - 2*X[:, 4*i+1] + X[:, 4*i] for i=0..15
    for i in range(N_DIFF2):
        feats[:, D + N_DIFF1 + i] = X[:, 4*i + 2] - 2*X[:, 4*i + 1] + X[:, 4*i]

    # Global stats (10)
    g_start = D + N_DIFF1 + N_DIFF2
    feats[:, g_start + 0] = X.mean(axis=1)
    feats[:, g_start + 1] = X.std(axis=1)
    feats[:, g_start + 2] = X.min(axis=1)
    feats[:, g_start + 3] = X.max(axis=1)
    # median
    feats[:, g_start + 4] = np.median(X, axis=1)
    # IQR (75th - 25th percentile)
    q75 = np.percentile(X, 75, axis=1)
    q25 = np.percentile(X, 25, axis=1)
    feats[:, g_start + 5] = q75 - q25
    # zero-cross rate on centered signal
    Xc = X - X.mean(axis=1, keepdims=True)
    zc = ((Xc[:, :-1] * Xc[:, 1:]) < 0).sum(axis=1).astype(np.float32) / (D - 1)
    feats[:, g_start + 6] = zc
    # peak count (local maxima)
    peaks = ((X[:, 1:-1] > X[:, :-2]) & (X[:, 1:-1] > X[:, 2:])).sum(axis=1).astype(np.float32)
    feats[:, g_start + 7] = peaks
    # max |diff1|
    diff1_all = np.abs(X[:, 1:] - X[:, :-1])
    feats[:, g_start + 8] = diff1_all.max(axis=1)
    # energy
    feats[:, g_start + 9] = (X * X).sum(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features
    F = extract_features(X_bytes)  # (n, 122)

    # Compute normalization stats per feature
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    F_norm = ((F - f_mean) / f_std).astype(np.float32)

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f_batch = F_norm[idx]
            y_batch = y[idx]
            logits = f_batch @ W + b
            g = softmax_grad(logits, y_batch)
            grad_W = f_batch.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Split f_mean/f_std into named sections for infer.c
    raw_mean = f_mean[:D]
    raw_std = f_std[:D]
    diff1_mean = f_mean[D:D+N_DIFF1]
    diff1_std = f_std[D:D+N_DIFF1]
    diff2_mean = f_mean[D+N_DIFF1:D+N_DIFF1+N_DIFF2]
    diff2_std = f_std[D+N_DIFF1:D+N_DIFF1+N_DIFF2]
    glob_mean = f_mean[D+N_DIFF1+N_DIFF2:]
    glob_std = f_std[D+N_DIFF1+N_DIFF2:]

    out = struct.pack("<4i", MAGIC, D, N_FEAT, C)
    out += raw_mean.astype("<f4").tobytes()
    out += raw_std.astype("<f4").tobytes()
    out += diff1_mean.astype("<f4").tobytes()
    out += diff1_std.astype("<f4").tobytes()
    out += diff2_mean.astype("<f4").tobytes()
    out += diff2_std.astype("<f4").tobytes()
    out += glob_mean.astype("<f4").tobytes()
    out += glob_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    expected_size = 16 + 4 * (D*2 + N_DIFF1*2 + N_DIFF2*2 + N_GLOB*2 + N_FEAT*C + C)
    assert len(out) == expected_size, f"size mismatch: {len(out)} != {expected_size}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* ts_feat_logreg infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic(0x5453464C), d=64, n_feat=122, C=2,
 *   raw_mean[64], raw_std[64], diff1_mean[32], diff1_std[32], diff2_mean[16], diff2_std[16],
 *   glob_mean[10], glob_std[10], W[122][2], b[2] (all float32 LE). */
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

static float median_of_64(const unsigned char *x) {
    uint16_t hist[256] = {0};
    for (int i = 0; i < 64; i++) hist[x[i]]++;
    int cum = 0, target = 32;
    for (int v = 0; v < 256; v++) {
        cum += hist[v];
        if (cum >= target) return (float)v;
    }
    return 255.0f;
}

static float iqr_of_64(const unsigned char *x) {
    uint16_t hist[256] = {0};
    for (int i = 0; i < 64; i++) hist[x[i]]++;
    auto percentile = [&](float p) -> float {
        int target = (int)(p * 63 + 0.5f);
        int cum = 0;
        for (int v = 0; v < 256; v++) {
            cum += hist[v];
            if (cum > target) return (float)v;
        }
        return 255.0f;
    };
    return percentile(0.75f) - percentile(0.25f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != 64 || n_feat != 122 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const int N_DIFF1 = 32, N_DIFF2 = 16, N_GLOB = 10;
    long expected = 16L + 4L * (64*2 + 32*2 + 16*2 + 10*2 + 122*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *raw_mean = p; p += 64;
    const float *raw_std  = p; p += 64;
    const float *diff1_mean = p; p += 32;
    const float *diff1_std  = p; p += 32;
    const float *diff2_mean = p; p += 16;
    const float *diff2_std  = p; p += 16;
    const float *glob_mean = p; p += 10;
    const float *glob_std  = p; p += 10;
    const float *W = p; p += 122 * 2;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[122];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Raw features (64) - normalized per-position
        for (int j = 0; j < 64; j++) {
            feat[j] = ((float)xi[j] - raw_mean[j]) / raw_std[j];
        }

        // 1st differences at stride 2 (32)
        for (int j = 0; j < 32; j++) {
            float diff = (float)xi[2*j + 1] - (float)xi[2*j];
            feat[64 + j] = (diff - diff1_mean[j]) / diff1_std[j];
        }

        // 2nd differences at stride 4 (16)
        for (int j = 0; j < 16; j++) {
            float diff2 = (float)xi[4*j + 2] - 2.0f*(float)xi[4*j + 1] + (float)xi[4*j];
            feat[64 + 32 + j] = (diff2 - diff2_mean[j]) / diff2_std[j];
        }

        // Global stats (10)
        int gbase = 64 + 32 + 16; // 112
        float sum = 0.0f, sum2 = 0.0f;
        unsigned char minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
            if (xi[j] < minv) minv = xi[j];
            if (xi[j] > maxv) maxv = xi[j];
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 0.0f;
        feat[gbase + 0] = (mean - glob_mean[0]) / glob_std[0];
        feat[gbase + 1] = (std - glob_mean[1]) / glob_std[1];
        feat[gbase + 2] = ((float)minv - glob_mean[2]) / glob_std[2];
        feat[gbase + 3] = ((float)maxv - glob_mean[3]) / glob_std[3];
        feat[gbase + 4] = (median_of_64(xi) - glob_mean[4]) / glob_std[4];
        feat[gbase + 5] = (iqr_of_64(xi) - glob_mean[5]) / glob_std[5];

        // Zero-cross rate on centered
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float a = (float)xi[j] - mean;
            float b = (float)xi[j+1] - mean;
            if (a * b < 0) zc++;
        }
        feat[gbase + 6] = ((float)zc / 63.0f - glob_mean[6]) / glob_std[6];

        // Peak count
        int peaks = 0;
        for (int j = 1; j < 63; j++) {
            if (xi[j] > xi[j-1] && xi[j] > xi[j+1]) peaks++;
        }
        feat[gbase + 7] = ((float)peaks - glob_mean[7]) / glob_std[7];

        // Max |diff1|
        float max_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf((float)xi[j+1] - (float)xi[j]);
            if (d > max_abs_diff1) max_abs_diff1 = d;
        }
        feat[gbase + 8] = (max_abs_diff1 - glob_mean[8]) / glob_std[8];

        // Energy
        feat[gbase + 9] = (sum2 - glob_mean[9]) / glob_std[9];

        // Logistic regression: logits = feat @ W + b
        logits[0] = b[0];
        logits[1] = b[1];
        for (int f = 0; f < 122; f++) {
            logits[0] += feat[f] * W[f * 2 + 0];
            logits[1] += feat[f] * W[f * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```