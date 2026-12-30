```hypothesis
Family: label-temporal-linear. It computes temporal features (raw samples, first/second differences, and statistics like mean, std, max abs diff, zero-crossings) from the 64-sample windows, then trains a linear classifier. This captures spike, level shift, and frequency-change anomalies better than per-byte linear while keeping inference at ~200 multiply-adds per item. If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X is (n, 64) uint8
    n = X.shape[0]
    raw = X.astype(np.float32) / 255.0
    diff1 = (X[:, 1:].astype(np.float32) - X[:, :-1].astype(np.float32)) / 255.0
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    mean_raw = raw.mean(axis=1, keepdims=True)
    std_raw = raw.std(axis=1, keepdims=True) + 1e-8
    max_raw = raw.max(axis=1, keepdims=True)
    min_raw = raw.min(axis=1, keepdims=True)
    half = 32
    mean_first = raw[:, :half].mean(axis=1, keepdims=True)
    mean_second = raw[:, half:].mean(axis=1, keepdims=True)
    mean_diff = mean_second - mean_first
    max_abs_diff1 = np.abs(diff1).max(axis=1, keepdims=True)
    sign_changes = ((diff1[:, 1:] * diff1[:, :-1]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    mean_abs_diff1 = np.abs(diff1).mean(axis=1, keepdims=True)
    std_diff1 = diff1.std(axis=1, keepdims=True) + 1e-8
    feats = np.concatenate([
        raw,
        diff1,
        diff2,
        mean_raw,
        std_raw,
        max_raw,
        min_raw,
        mean_diff,
        max_abs_diff1,
        sign_changes,
        mean_abs_diff1,
        std_diff1
    ], axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    X = compute_features(X_bytes)
    n, F = X.shape
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    magic = 0x54454D50
    out = struct.pack("<3i", magic, F, C)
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

static void compute_features(const unsigned char *x, float *feat) {
    float raw[64];
    for (int i = 0; i < 64; ++i) raw[i] = x[i] / 255.0f;
    float diff1[63];
    for (int i = 0; i < 63; ++i) diff1[i] = (x[i+1] - x[i]) / 255.0f;
    float diff2[62];
    for (int i = 0; i < 62; ++i) diff2[i] = diff1[i+1] - diff1[i];

    int idx = 0;
    for (int i = 0; i < 64; ++i) feat[idx++] = raw[i];
    for (int i = 0; i < 63; ++i) feat[idx++] = diff1[i];
    for (int i = 0; i < 62; ++i) feat[idx++] = diff2[i];

    float mean_raw = 0.0f;
    for (int i = 0; i < 64; ++i) mean_raw += raw[i];
    mean_raw /= 64.0f;
    feat[idx++] = mean_raw;

    float var_raw = 0.0f;
    for (int i = 0; i < 64; ++i) { float d = raw[i] - mean_raw; var_raw += d*d; }
    float std_raw = sqrtf(var_raw / 64.0f) + 1e-8f;
    feat[idx++] = std_raw;

    float max_raw = raw[0], min_raw = raw[0];
    for (int i = 1; i < 64; ++i) {
        if (raw[i] > max_raw) max_raw = raw[i];
        if (raw[i] < min_raw) min_raw = raw[i];
    }
    feat[idx++] = max_raw;
    feat[idx++] = min_raw;

    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; ++i) mean_first += raw[i];
    for (int i = 32; i < 64; ++i) mean_second += raw[i];
    mean_first /= 32.0f; mean_second /= 32.0f;
    feat[idx++] = mean_second - mean_first;

    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; ++i) {
        float a = fabsf(diff1[i]);
        if (a > max_abs_diff1) max_abs_diff1 = a;
    }
    feat[idx++] = max_abs_diff1;

    int sign_changes = 0;
    for (int i = 0; i < 62; ++i) {
        if (diff1[i] * diff1[i+1] < 0.0f) sign_changes++;
    }
    feat[idx++] = (float)sign_changes;

    float mean_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; ++i) mean_abs_diff1 += fabsf(diff1[i]);
    mean_abs_diff1 /= 63.0f;
    feat[idx++] = mean_abs_diff1;

    float mean_diff1 = 0.0f;
    for (int i = 0; i < 63; ++i) mean_diff1 += diff1[i];
    mean_diff1 /= 63.0f;
    float var_diff1 = 0.0f;
    for (int i = 0; i < 63; ++i) { float d = diff1[i] - mean_diff1; var_diff1 += d*d; }
    float std_diff1 = sqrtf(var_diff1 / 63.0f) + 1e-8f;
    feat[idx++] = std_diff1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 199) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    long expected = 12 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *b    = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; ++i) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; ++c) score[c] = b[c];
        for (int f = 0; f < F; ++f) {
            float z = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; ++c) score[c] += z * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; ++c) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```