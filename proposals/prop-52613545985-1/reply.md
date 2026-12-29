```hypothesis
Family: label-anomaly-feat (handcrafted features + linear head).
Why: The anomalies are spikes, level shifts, and frequency changes in a 64-sample sinusoid.
Per-byte linear models cannot easily capture temporal patterns (e.g., a spike is a single large
difference, a level shift changes the mean, a frequency change alters autocorrelation).
A small set of deterministic, cheap features (mean, std, diff stats, linear-fit residual,
lag-1 autocorrelation, median deviation) summarises these anomalies. A linear head on top
is tiny (≈20 features × 2 classes) and inference is ~O(64) FLOPs, far cheaper than the
per-byte 256-entry tables of label-linear. If dev accuracy does not beat label-linear,
it means the per-byte model already captures the anomalies or our features are insufficient.
```

```python
"""label-anomaly-feat: handcrafted features + linear head for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weight format (little-endian):
  uint32 magic=0x46454154 ('FEAT'), uint32 F, uint32 C
  float32 feature_mean[F], float32 feature_std[F]
  float32 weight[F*C] (row-major: feature-major, then class), float32 bias[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
L2_GRID = [1e-5, 1e-4, 1e-3, 1e-2]  # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """uint8[64] -> float32[64] in [-4, 4]."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(x):
    """x: float32[64] -> float32[F] (F=20)."""
    # Basic stats
    mean = x.mean()
    std = x.std()
    xmax = x.max()
    xmin = x.min()
    # First differences
    d1 = x[1:] - x[:-1]
    d1_mean = d1.mean()
    d1_std = d1.std()
    d1_max = d1.max()
    d1_min = d1.min()
    d1_abs_mean = np.abs(d1).mean()
    # Second differences
    d2 = d1[1:] - d1[:-1]
    d2_mean = d2.mean()
    d2_std = d2.std()
    d2_max = d2.max()
    d2_min = d2.min()
    d2_abs_mean = np.abs(d2).mean()
    # Linear fit (least squares on t=0..63)
    t = np.arange(64, dtype=np.float32)
    t_mean = t.mean()
    x_mean = mean
    slope = ((t - t_mean) * (x - x_mean)).sum() / ((t - t_mean)**2).sum()
    intercept = x_mean - slope * t_mean
    fit = intercept + slope * t
    resid = x - fit
    max_abs_resid = np.abs(resid).max()
    # Lag-1 autocorrelation
    x0 = x[:-1]; x1 = x[1:]
    if x0.std() > 0 and x1.std() > 0:
        acf1 = np.corrcoef(x0, x1)[0,1]
    else:
        acf1 = 0.0
    # High-frequency energy (sum of squared second differences)
    hf_energy = (d2**2).sum()
    # Spike detector: max absolute deviation from median
    median = np.median(x)
    max_abs_dev_median = np.abs(x - median).max()
    feats = np.array([mean, std, xmax, xmin,
                      d1_mean, d1_std, d1_max, d1_min, d1_abs_mean,
                      d2_mean, d2_std, d2_max, d2_min, d2_abs_mean,
                      slope, intercept, max_abs_resid,
                      acf1, hf_energy, max_abs_dev_median], dtype=np.float32)
    return feats

def softmax_grad(logits, y):
    """logits: (B, C), y: (B,) -> grad (B, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def train_linear(Z, y, C, l2, rng, epochs):
    """Adam on linear logits. Z: (n, F) float32, y: (n,) int64."""
    n, F = Z.shape
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)          # (B, C)
            grad_W = z.T @ g + L2 * W             # (F, C)
            grad_b = g.sum(axis=0)                # (C,)
            t += 1
            # Adam updates
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9**t)
            vW_hat = vW / (1 - 0.999**t)
            mb_hat = mb / (1 - 0.9**t)
            vb_hat = vb / (1 - 0.999**t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b

def accuracy(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # Feature extraction
    rng = np.random.default_rng(SEED)
    feats_list = [extract_features(dequantize(X_bytes[i])) for i in range(n)]
    Z = np.stack(feats_list)  # (n, F)
    F = Z.shape[1]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    Z_tr, Z_va = Z[:split], Z[split:]
    y_tr, y_va = y[:split], y[split:]
    # Standardize on training split
    f_mean = Z_tr.mean(axis=0).astype(np.float32)
    f_std = Z_tr.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z_tr = (Z_tr - f_mean) / f_std
    Z_va = (Z_va - f_mean) / f_std
    # Grid search L2 on validation
    best_l2, best_acc = None, -1.0
    for l2 in L2_GRID:
        W, b = train_linear(Z_tr, y_tr, C, l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / split)))
        acc = accuracy(Z_va, y_va, W, b)
        if acc > best_acc:
            best_acc, best_l2 = acc, l2
    # Retrain on all data with best L2
    Z_all = (Z - f_mean) / f_std
    W, b = train_linear(Z_all, y, C, best_l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    # Save weights
    magic = 0x46454154  # 'FEAT'
    out = struct.pack("<3I", magic, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()      # (F, C) row-major
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anomaly-feat inference: ./infer weights.bin in.rec N
 * Each input record = 64 bytes. Output = 1 byte class (0 or 1). */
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
    /* Dequantize to [-4,4] */
    float s[64];
    for (int i = 0; i < 64; i++) s[i] = (x[i] / 255.0f) * 8.0f - 4.0f;
    /* Basic stats */
    float mean = 0, std = 0, xmax = s[0], xmin = s[0];
    for (int i = 0; i < 64; i++) {
        mean += s[i];
        if (s[i] > xmax) xmax = s[i];
        if (s[i] < xmin) xmin = s[i];
    }
    mean /= 64.0f;
    for (int i = 0; i < 64; i++) std += (s[i] - mean) * (s[i] - mean);
    std = sqrtf(std / 64.0f);
    /* First differences */
    float d1[63];
    float d1_mean = 0, d1_std = 0, d1_max = d1[0], d1_min = d1[0], d1_abs_mean = 0;
    for (int i = 0; i < 63; i++) {
        d1[i] = s[i+1] - s[i];
        d1_mean += d1[i];
        if (d1[i] > d1_max) d1_max = d1[i];
        if (d1[i] < d1_min) d1_min = d1[i];
        d1_abs_mean += fabsf(d1[i]);
    }
    d1_mean /= 63.0f;
    d1_abs_mean /= 63.0f;
    for (int i = 0; i < 63; i++) d1_std += (d1[i] - d1_mean) * (d1[i] - d1_mean);
    d1_std = sqrtf(d1_std / 63.0f);
    /* Second differences */
    float d2[62];
    float d2_mean = 0, d2_std = 0, d2_max = d2[0], d2_min = d2[0], d2_abs_mean = 0;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        d2_mean += d2[i];
        if (d2[i] > d2_max) d2_max = d2[i];
        if (d2[i] < d2_min) d2_min = d2[i];
        d2_abs_mean += fabsf(d2[i]);
    }
    d2_mean /= 62.0f;
    d2_abs_mean /= 62.0f;
    for (int i = 0; i < 62; i++) d2_std += (d2[i] - d2_mean) * (d2[i] - d2_mean);
    d2_std = sqrtf(d2_std / 62.0f);
    /* Linear fit */
    float t_mean = 31.5f;
    float num = 0, den = 0;
    for (int i = 0; i < 64; i++) {
        float ti = i - t_mean;
        num += ti * (s[i] - mean);
        den += ti * ti;
    }
    float slope = (den != 0) ? num / den : 0;
    float intercept = mean - slope * t_mean;
    float max_abs_resid = 0;
    for (int i = 0; i < 64; i++) {
        float fit = intercept + slope * i;
        float r = fabsf(s[i] - fit);
        if (r > max_abs_resid) max_abs_resid = r;
    }
    /* Lag-1 autocorrelation */
    float acf1 = 0;
    float std0 = 0, std1 = 0, cov = 0;
    for (int i = 0; i < 63; i++) {
        std0 += (s[i] - mean) * (s[i] - mean);
        std1 += (s[i+1] - mean) * (s[i+1] - mean);
        cov += (s[i] - mean) * (s[i+1] - mean);
    }
    if (std0 > 0 && std1 > 0) acf1 = cov / sqrtf(std0 * std1);
    /* High-frequency energy */
    float hf_energy = 0;
    for (int i = 0; i < 62; i++) hf_energy += d2[i] * d2[i];
    /* Median deviation (approximate median via nth_element not available; use mean as proxy) */
    float median = mean; // fallback
    // Simple O(n^2) median for 64 elements is fine
    float sorted[64];
    memcpy(sorted, s, 64*sizeof(float));
    for (int i = 0; i < 64; i++) {
        for (int j = i+1; j < 64; j++) if (sorted[j] < sorted[i]) { float tmp=sorted[i]; sorted[i]=sorted[j]; sorted[j]=tmp; }
    }
    median = (sorted[31] + sorted[32]) * 0.5f;
    float max_abs_dev_median = 0;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(s[i] - median);
        if (d > max_abs_dev_median) max_abs_dev_median = d;
    }
    /* Pack features in same order as Python */
    feat[0] = mean; feat[1] = std; feat[2] = xmax; feat[3] = xmin;
    feat[4] = d1_mean; feat[5] = d1_std; feat[6] = d1_max; feat[7] = d1_min; feat[8] = d1_abs_mean;
    feat[9] = d2_mean; feat[10] = d2_std; feat[11] = d2_max; feat[12] = d2_min; feat[13] = d2_abs_mean;
    feat[14] = slope; feat[15] = intercept; feat[16] = max_abs_resid;
    feat[17] = acf1; feat[18] = hf_energy; feat[19] = max_abs_dev_median;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 20) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    size_t expect = 12 + 4L*F + 4L*F + 4L*F*C + 4L*C;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }
    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + F;
    const float *W      = f_std + F;       // [F][C] row-major
    const float *b      = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        // Standardize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - f_mean[f]) / f_std[f];
        // Linear scores
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) sum += feat[f] * W[(long)f * C + c];
            score[c] = sum;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```