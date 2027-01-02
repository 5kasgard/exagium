```hypothesis
Family: label-anomfeat (hand-crafted anomaly features + linear model).
Why: The anomalies (spike, level shift, frequency change) produce distinct statistical signatures in 64-sample windows. A small set of tailored features (mean, std, max abs diff, zero-crossings, half-window mean diff, autocorrelation lags) captures these better than raw bytes for a linear model, yielding higher accuracy with far fewer multiply-adds at inference.
Failure signal: Dev accuracy ≤ label-linear baseline (≈0.90) or feature extraction cost pushes instructions/item above label-linear.
```

```python
"""label-anomfeat: hand-crafted features for anomaly windows + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (14): mean, std, min, max, median, zero-crossings, acf1, acf2,
               half_mean_diff, max_abs_diff, max_abs_2nd_diff,
               spike_count (|diff|>4σ), flat_count (|diff|<0.1σ), energy.
Exported: magic 0x414E4F46, F=14, C=2; float32 feat_mean[F], feat_std[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, 14), dtype=np.float32)
    # basic stats
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1) + 1e-6
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = np.median(x, axis=1)
    # zero crossings (after removing mean)
    xc = x - x.mean(axis=1, keepdims=True)
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    feats[:, 5] = zc
    # autocorrelation lags 1,2
    var = (xc ** 2).sum(axis=1) + 1e-6
    acf1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / var
    acf2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / var
    feats[:, 6] = acf1
    feats[:, 7] = acf2
    # half-window mean diff (level shift)
    half = d // 2
    feats[:, 8] = x[:, :half].mean(axis=1) - x[:, half:].mean(axis=1)
    # max abs first diff (spike)
    diff1 = np.abs(x[:, 1:] - x[:, :-1])
    feats[:, 9] = diff1.max(axis=1)
    # max abs second diff (frequency change)
    diff2 = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2])
    feats[:, 10] = diff2.max(axis=1)
    # spike count: |diff| > 4*std(diff)
    diff1_std = diff1.std(axis=1, keepdims=True) + 1e-6
    feats[:, 11] = (diff1 > 4 * diff1_std).sum(axis=1)
    # flat count: |diff| < 0.1*std(diff)
    feats[:, 12] = (diff1 < 0.1 * diff1_std).sum(axis=1)
    # energy (sum of squares)
    feats[:, 13] = (x ** 2).sum(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = extract_features(X_raw)
    n, F = X.shape
    rng = np.random.default_rng(SEED)
    # z-score features
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0) + 1e-6
    Z = ((X - feat_mean) / feat_std).astype(np.float32)
    # linear model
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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<4i", MAGIC, F, 0, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights layout: magic(ANOF), F, 0, C; float32 feat_mean[F], feat_std[F], W[F][C], b[C]. */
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

static void extract_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = sqrtf(var + 1e-6f);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    // median (approximate via sorting 64 elements)
    float sorted[64];
    for (int i = 0; i < 64; i++) sorted[i] = (float)x[i];
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j + 1] = sorted[j]; j--; }
        sorted[j + 1] = key;
    }
    feat[4] = (sorted[31] + sorted[32]) * 0.5f;
    // zero crossings
    int zc = 0;
    float xc_prev = sorted[0] - mean; // actually need original order! redo:
    // recompute zero crossings on original order
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = (float)x[i] - mean;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i + 1] < 0.0f) zc++;
    feat[5] = (float)zc;
    // autocorrelation lags 1,2
    float var_sum = 0.0f;
    for (int i = 0; i < 64; i++) var_sum += xc[i] * xc[i];
    float acf1 = 0.0f, acf2 = 0.0f;
    for (int i = 0; i < 63; i++) acf1 += xc[i] * xc[i + 1];
    for (int i = 0; i < 62; i++) acf2 += xc[i] * xc[i + 2];
    feat[6] = acf1 / (var_sum + 1e-6f);
    feat[7] = acf2 / (var_sum + 1e-6f);
    // half mean diff
    float sum_first = 0.0f, sum_last = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += (float)x[i];
    for (int i = 32; i < 64; i++) sum_last += (float)x[i];
    feat[8] = sum_first / 32.0f - sum_last / 32.0f;
    // max abs first diff
    float max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf((float)x[i + 1] - (float)x[i]);
        if (d > max_abs_diff) max_abs_diff = d;
    }
    feat[9] = max_abs_diff;
    // max abs second diff
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf((float)x[i + 2] - 2.0f * (float)x[i + 1] + (float)x[i]);
        if (d > max_abs_diff2) max_abs_diff2 = d;
    }
    feat[10] = max_abs_diff2;
    // spike count and flat count
    float diffs[63];
    for (int i = 0; i < 63; i++) diffs[i] = fabsf((float)x[i + 1] - (float)x[i]);
    float diff_mean = 0.0f, diff_sum2 = 0.0f;
    for (int i = 0; i < 63; i++) { diff_mean += diffs[i]; diff_sum2 += diffs[i] * diffs[i]; }
    diff_mean /= 63.0f;
    float diff_std = sqrtf(diff_sum2 / 63.0f - diff_mean * diff_mean + 1e-6f);
    int spike_cnt = 0, flat_cnt = 0;
    for (int i = 0; i < 63; i++) {
        if (diffs[i] > 4.0f * diff_std) spike_cnt++;
        if (diffs[i] < 0.1f * diff_std) flat_cnt++;
    }
    feat[11] = (float)spike_cnt;
    feat[12] = (float)flat_cnt;
    // energy
    feat[13] = sum2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 14 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < C; c++) scores[c] += z * W[(long)f * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```