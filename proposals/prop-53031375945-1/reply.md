```hypothesis
Family: label-featlog2 (feature-based logistic regression).  
Why: The anomaly types (spike, level shift, frequency change) manifest as distinct statistical signatures in 64-sample windows. A hand-crafted feature set (mean, variance, first-difference stats, autocorrelations, spike counts, level-shift indicators) captures these with O(64) work. Logistic regression on 14 features is extremely cheap at inference (~5k instructions) and should surpass the linear model's 0.9695 accuracy.  
Failure signal: If dev accuracy ≤ 0.97, the feature set is insufficient and we need richer temporal features.
```

```python
"""label-featlog2: feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (14): mean, std, diff_mean, diff_std, diff_max, diff_min,
               acf1, acf2, acf3, spike_count, max_abs_dev_median,
               level_shift_mean, level_shift_var, spike_ratio.
Exports: magic 0x46454154, n_features (int32), weights[14] (float32), bias (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

N_FEATURES = 14
MAGIC = 0x46454154  # 'FEAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0)) - 4.0

def compute_features(x):  # x: (64,) float32
    feats = np.zeros(N_FEATURES, np.float32)
    n = x.shape[0]
    feats[0] = x.mean()
    feats[1] = x.std()
    diff = x[1:] - x[:-1]
    feats[2] = diff.mean()
    feats[3] = diff.std()
    feats[4] = diff.max()
    feats[5] = diff.min()
    # autocorrelations
    xc = x - feats[0]
    denom = (xc * xc).sum()
    if denom > 0:
        for lag, idx in [(1,6), (2,7), (3,8)]:
            if lag < n:
                feats[idx] = (xc[:-lag] * xc[lag:]).sum() / denom
    # spike count: |x - mean| > 3*std
    std = feats[1]
    if std > 0:
        feats[9] = np.sum(np.abs(x - feats[0]) > 3 * std)
    # max absolute deviation from median
    feats[10] = np.max(np.abs(x - np.median(x)))
    # level shift: difference between first and second half
    half = n // 2
    feats[11] = x[:half].mean() - x[half:].mean()
    feats[12] = x[:half].var() - x[half:].var()
    # spike ratio: max|diff| / (diff_std + eps)
    feats[13] = feats[4] / (feats[3] + 1e-6)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize and compute features
    X_feat = np.zeros((n, N_FEATURES), np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        X_feat[i] = compute_features(x)

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=N_FEATURES).astype(np.float32)
    b = np.float32(0.0)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_feat[idx], y[idx]
            # logistic regression gradient
            logits = Xb @ W + b
            # stable sigmoid
            max_logits = np.maximum(logits, 0)
            log_exp = max_logits + np.log(np.exp(-max_logits) + np.exp(logits - max_logits))
            probs = np.exp(logits - log_exp)
            grad_logits = probs
            grad_logits[np.arange(len(yb)), yb] -= 1.0
            grad_logits /= len(yb)
            grad_W = Xb.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum()
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<II", MAGIC, N_FEATURES)
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-featlog2 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte per record (class 0 or 1).
 * Weights format: uint32 magic (0x46454154), uint32 n_features (14),
 *                 float32 weights[14], float32 bias. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    uint32_t nfeat = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    if (magic != 0x46454154 || nfeat != 14) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 8 + 14 * 4 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 8);
    const float bias = *((const float *)(wb + 8 + 14 * 4));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14];
    float xf[64];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize: xf = byte * (8/255) - 4
        for (int j = 0; j < 64; j++) {
            xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }
        // features
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        feat[0] = mean;

        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        var /= 64.0f;
        float std = sqrtf(var);
        feat[1] = std;

        float diff_sum = 0.0f, diff_sq = 0.0f;
        float diff_max = -1e9f, diff_min = 1e9f;
        float diffs[63];
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            diffs[j] = d;
            diff_sum += d;
            diff_sq += d * d;
            if (d > diff_max) diff_max = d;
            if (d < diff_min) diff_min = d;
        }
        float diff_mean = diff_sum / 63.0f;
        float diff_std = sqrtf(diff_sq / 63.0f - diff_mean * diff_mean);
        feat[2] = diff_mean;
        feat[3] = diff_std;
        feat[4] = diff_max;
        feat[5] = diff_min;

        // autocorrelations
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        if (denom > 0) {
            float acf1 = 0, acf2 = 0, acf3 = 0;
            for (int j = 0; j < 63; j++) acf1 += xc[j] * xc[j+1];
            for (int j = 0; j < 62; j++) acf2 += xc[j] * xc[j+2];
            for (int j = 0; j < 61; j++) acf3 += xc[j] * xc[j+3];
            feat[6] = acf1 / denom;
            feat[7] = acf2 / denom;
            feat[8] = acf3 / denom;
        } else {
            feat[6] = feat[7] = feat[8] = 0.0f;
        }

        // spike count
        int spike_cnt = 0;
        if (std > 0) {
            float thr = 3.0f * std;
            for (int j = 0; j < 64; j++) if (fabsf(xf[j] - mean) > thr) spike_cnt++;
        }
        feat[9] = (float)spike_cnt;

        // max absolute deviation from median
        // simple median via sorting 64 elements (small, use insertion sort)
        float sorted[64];
        memcpy(sorted, xf, 64 * sizeof(float));
        for (int j = 1; j < 64; j++) {
            float key = sorted[j];
            int k = j - 1;
            while (k >= 0 && sorted[k] > key) { sorted[k+1] = sorted[k]; k--; }
            sorted[k+1] = key;
        }
        float median = (sorted[31] + sorted[32]) * 0.5f;
        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float dev = fabsf(xf[j] - median);
            if (dev > max_dev) max_dev = dev;
        }
        feat[10] = max_dev;

        // level shift mean and var
        float mean1 = 0.0f, mean2 = 0.0f, var1 = 0.0f, var2 = 0.0f;
        for (int j = 0; j < 32; j++) mean1 += xf[j];
        for (int j = 32; j < 64; j++) mean2 += xf[j];
        mean1 /= 32.0f; mean2 /= 32.0f;
        feat[11] = mean1 - mean2;
        for (int j = 0; j < 32; j++) var1 += (xf[j] - mean1) * (xf[j] - mean1);
        for (int j = 32; j < 64; j++) var2 += (xf[j] - mean2) * (xf[j] - mean2);
        var1 /= 32.0f; var2 /= 32.0f;
        feat[12] = var1 - var2;

        // spike ratio
        feat[13] = diff_max / (diff_std + 1e-6f);

        // logistic regression score
        float score = bias;
        for (int f = 0; f < 14; f++) score += feat[f] * W[f];
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```