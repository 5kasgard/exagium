```hypothesis
Family: label-stat-linear. Anomalies (spikes, level shifts, frequency changes) manifest clearly in a handful of statistical features (mean, variance, range, zero-crossings, autocorrelations, etc.). A linear model on these ~17 features captures the anomalies better than a per-byte linear model, with far fewer parameters (17 vs 64) and lower inference cost (no per-byte lookup tables). If dev accuracy does not exceed label-linear, the feature set is insufficient for this anomaly type.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen via prior tuning on the 20% tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # max samples seen

# Feature indices (17 features)
# 0: mean, 1: std, 2: min, 3: max, 4: range, 5: mad,
# 6: prop_upper, 7: prop_lower,
# 8: mean_abs_diff, 9: max_abs_diff,
# 10: zero_cross, 11: acf1, 12: acf2, 13: acf3,
# 14: sum_sq_diff, 15: skewness, 16: bias (constant 1.0)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 17) float32 features (no bias)"""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)  # 0..255
    feats = np.zeros((n, 17), dtype=np.float32)
    for i in range(n):
        x = X[i]
        mean = x.mean()
        centered = x - mean
        std = centered.std()
        if std == 0:
            std = 1.0
        feats[i, 0] = mean
        feats[i, 1] = std
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = feats[i, 3] - feats[i, 2]
        feats[i, 5] = np.abs(centered).mean()
        feats[i, 6] = (x > mean + 2*std).mean()
        feats[i, 7] = (x < mean - 2*std).mean()
        diff = x[1:] - x[:-1]  # length 63
        feats[i, 8] = np.abs(diff).mean()
        feats[i, 9] = np.abs(diff).max()
        zc = ((centered[1:] * centered[:-1]) < 0).sum()
        feats[i, 10] = zc / 63.0
        denom = (centered**2).sum()
        if denom > 0:
            feats[i, 11] = (centered[1:] * centered[:-1]).sum() / denom
            feats[i, 12] = (centered[2:] * centered[:-2]).sum() / denom
            feats[i, 13] = (centered[3:] * centered[:-3]).sum() / denom
        else:
            feats[i, 11] = feats[i, 12] = feats[i, 13] = 0.0
        feats[i, 14] = (diff**2).sum()
        feats[i, 15] = (centered**3).mean() / (std**3) if std > 0 else 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]  # 2

    # Compute features
    Z = compute_features(X_bytes)  # (n, 17)
    n, d = Z.shape
    # Add bias column
    Z = np.hstack([Z, np.ones((n, 1), dtype=np.float32)])  # (n, 18)
    d += 1

    rng = np.random.default_rng(SEED)
    # Logistic regression weights (d, C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    # Adam state
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W
            g = softmax_grad(logits, yy)  # (batch, C)
            grad = z.T @ g + L2 * W  # (d, C)
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # We only need class 1 weight vector for binary classification (class 1 vs 0)
    # Since we used two outputs, we can take difference? But we trained with two outputs.
    # For inference we compute logits for both classes and pick argmax.
    # We'll store the full weight matrix (18, 2) and bias is included in last row.
    # Magic: 0x53544C46 (STLF)
    out = struct.pack("<2i", 0x53544C46, d)  # magic, num_features (including bias)
    out += W.astype("<f4").tobytes()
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

/* Compute 17 features (+ bias) from 64 bytes. */
static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += (float)x[i];
    float mean = sum / 64.0f;

    float centered[64];
    float var = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        centered[i] = v - mean;
        var += centered[i] * centered[i];
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float std = sqrtf(var / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float mad = 0.0f;
    int cnt_upper = 0, cnt_lower = 0;
    for (int i = 0; i < 64; i++) {
        mad += fabsf(centered[i]);
        if ((float)x[i] > mean + 2.0f * std) cnt_upper++;
        if ((float)x[i] < mean - 2.0f * std) cnt_lower++;
    }
    mad /= 64.0f;

    float diff[63];
    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f, sum_sq_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff[i] = (float)x[i+1] - (float)x[i];
        float ad = fabsf(diff[i]);
        mean_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_sq_diff += diff[i] * diff[i];
    }
    mean_abs_diff /= 63.0f;

    int zc = 0;
    for (int i = 1; i < 64; i++) {
        if (centered[i] * centered[i-1] < 0.0f) zc++;
    }
    float zero_cross = zc / 63.0f;

    float denom = var;  // sum of centered^2
    float acf1 = 0.0f, acf2 = 0.0f, acf3 = 0.0f;
    if (denom > 0.0f) {
        float num1 = 0.0f, num2 = 0.0f, num3 = 0.0f;
        for (int i = 1; i < 64; i++) num1 += centered[i] * centered[i-1];
        for (int i = 2; i < 64; i++) num2 += centered[i] * centered[i-2];
        for (int i = 3; i < 64; i++) num3 += centered[i] * centered[i-3];
        acf1 = num1 / denom;
        acf2 = num2 / denom;
        acf3 = num3 / denom;
    }

    float skew = 0.0f;
    if (std > 0.0f) {
        float m3 = 0.0f;
        for (int i = 0; i < 64; i++) m3 += centered[i] * centered[i] * centered[i];
        m3 /= 64.0f;
        skew = m3 / (std * std * std);
    }

    // Fill features (17 + bias)
    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;
    feat[5] = mad;
    feat[6] = cnt_upper / 64.0f;
    feat[7] = cnt_lower / 64.0f;
    feat[8] = mean_abs_diff;
    feat[9] = max_abs_diff;
    feat[10] = zero_cross;
    feat[11] = acf1;
    feat[12] = acf2;
    feat[13] = acf3;
    feat[14] = sum_sq_diff;
    feat[15] = skew;
    feat[16] = 1.0f;  // bias
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544C46) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1];  // should be 18
    if (d != 18) { fprintf(stderr, "bad feature count %d\n", d); return 3; }
    // weights: float32[d][2] (two classes)
    if (nw != 8 + (long)d * 2 * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 2);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[18];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // logits = feat^T W
        logits[0] = logits[1] = 0.0f;
        for (int j = 0; j < d; j++) {
            float f = feat[j];
            logits[0] += f * W[j * 2 + 0];
            logits[1] += f * W[j * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```