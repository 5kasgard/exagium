```hypothesis
The anomaly types (spike, level shift, frequency change) create distinct statistical signatures in the 64-sample window that per-byte linear models cannot capture efficiently. A logistic regression on 16 hand-crafted time-series features (moments, differences, autocorrelations, zero-crossings, spike/run counts) should detect these patterns with far fewer parameters and lower inference cost than label-linear's 64-byte table. If dev accuracy does not exceed label-linear by ≥0.5%, the feature set is insufficient and we would need richer features (e.g., FFT magnitudes) or a non-linear head.
```

```python
"""Feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Extracts 16 statistical features from each 64-byte window, standardizes them,
trains a 2-class logistic regression with Adam (same hyperparams as label-linear).
Exports: magic 0x46454154, F, C; float32 mean[F], std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16          # number of hand-crafted features
C = 2           # binary classification
MAGIC = 0x46454154  # 'FEAT' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    """Convert 0..255 bytes to float in [-4, 4]."""
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32 features."""
    n = X_bytes.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = bytes_to_float(X_bytes[i])
        # 1: mean, 2: std, 3: max, 4: min
        mu = x.mean()
        sd = x.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        # first and second differences
        d1 = np.diff(x)
        d2 = np.diff(d1)
        ad1 = np.abs(d1)
        ad2 = np.abs(d2)
        # 5: max |d1|, 6: mean |d1|, 7: max |d2|, 8: mean |d2|
        feats[i, 4] = ad1.max()
        feats[i, 5] = ad1.mean()
        feats[i, 6] = ad2.max()
        feats[i, 7] = ad2.mean()
        # 9: zero crossings of d1
        feats[i, 8] = np.sum(d1[:-1] * d1[1:] < 0)
        # 10-13: autocorrelations at lags 1,2,4,8
        for idx, lag in enumerate([1, 2, 4, 8]):
            if lag < len(x):
                feats[i, 9 + idx] = np.corrcoef(x[:-lag], x[lag:])[0, 1]
            else:
                feats[i, 9 + idx] = 0.0
        # 14: high-frequency energy (sum of d1^2)
        feats[i, 13] = np.sum(d1 * d1)
        # 15: spike count (samples > mu + 3*sd)
        feats[i, 14] = np.sum(x > mu + 3 * sd)
        # 16: longest run above mean
        above = x > mu
        runs = np.diff(np.concatenate(([0], above.astype(int), [0])))
        run_starts = np.where(runs == 1)[0]
        run_ends = np.where(runs == -1)[0]
        if len(run_starts) > 0:
            feats[i, 15] = (run_ends - run_starts).max()
        else:
            feats[i, 15] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # feature extraction
    Z = extract_features(X_bytes)
    # standardize features
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std
    # logistic regression weights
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
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<3i", MAGIC, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feature-based logistic regression inference for anomaly detection.
 * ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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

/* Compute 16 features from 64-byte window (uint8 -> float in [-4,4]) */
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float sum = 0, sum2 = 0, xmax = x[0], xmin = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        sum2 += x[i] * x[i];
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
    }
    float mu = sum / 64.0f;
    float sd = sqrtf(sum2 / 64.0f - mu * mu);
    if (sd < 1e-6f) sd = 1e-6f;

    feat[0] = mu;
    feat[1] = sd;
    feat[2] = xmax;
    feat[3] = xmin;

    float d1[63], d2[62];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];

    float max_ad1 = 0, mean_ad1 = 0, max_ad2 = 0, mean_ad2 = 0;
    for (int i = 0; i < 63; i++) {
        float a = fabsf(d1[i]);
        mean_ad1 += a;
        if (a > max_ad1) max_ad1 = a;
    }
    mean_ad1 /= 63.0f;
    for (int i = 0; i < 62; i++) {
        float a = fabsf(d2[i]);
        mean_ad2 += a;
        if (a > max_ad2) max_ad2 = a;
    }
    mean_ad2 /= 62.0f;
    feat[4] = max_ad1;
    feat[5] = mean_ad1;
    feat[6] = max_ad2;
    feat[7] = mean_ad2;

    int zero_cross = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0) zero_cross++;
    feat[8] = (float)zero_cross;

    int lags[4] = {1, 2, 4, 8};
    for (int li = 0; li < 4; li++) {
        int lag = lags[li];
        float num = 0, den1 = 0, den2 = 0;
        for (int i = 0; i < 64 - lag; i++) {
            float dx = x[i] - mu;
            float dy = x[i+lag] - mu;
            num += dx * dy;
            den1 += dx * dx;
            den2 += dy * dy;
        }
        feat[9 + li] = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;
    }

    float hf_energy = 0;
    for (int i = 0; i < 63; i++) hf_energy += d1[i] * d1[i];
    feat[13] = hf_energy;

    int spike_cnt = 0;
    float threshold = mu + 3.0f * sd;
    for (int i = 0; i < 64; i++) if (x[i] > threshold) spike_cnt++;
    feat[14] = (float)spike_cnt;

    int longest_run = 0, cur_run = 0;
    for (int i = 0; i < 64; i++) {
        if (x[i] > mu) { cur_run++; if (cur_run > longest_run) longest_run = cur_run; }
        else cur_run = 0;
    }
    feat[15] = (float)longest_run;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "unexpected feature/class count\n"); return 3; }
    long expected = 12 + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *b    = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], logit[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) {
                float z = (feat[f] - mean[f]) / std[f];
                sum += z * W[(long)f * C + c];
            }
            logit[c] = sum;
        }
        unsigned char best = logit[1] > logit[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```