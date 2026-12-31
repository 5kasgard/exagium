```hypothesis
Family: featlog (handcrafted temporal features + logistic regression). The anomalies (spikes ±8σ, level shifts +6σ, frequency changes) produce strong signatures in simple statistics: mean, variance, max diff, zero-crossing rate, half-window mean diff, and outlier counts. A logistic regression on 16 such features captures these patterns with far fewer parameters and lower inference cost than CNNs, while avoiding the broadcast/shape errors that plague deeper models. If dev accuracy < 0.975 or instructions/item > 5000, the feature set is insufficient or too costly.
```

```python
"""featlog: handcrafted temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.1, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, 16) float32 features."""
    n = X.shape[0]
    x = X.astype(np.float32)
    # Center and scale to approximate original range
    x = (x - 127.5) / 127.5 * 8.0  # roughly back to original sd units
    
    feats = np.zeros((n, 16), dtype=np.float32)
    
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # 4: range
    feats[:, 4] = feats[:, 2] - feats[:, 3]
    # 5: max abs diff (spike detector)
    diff = np.abs(np.diff(x, axis=1))
    feats[:, 5] = diff.max(axis=1)
    # 6: mean abs diff (frequency change)
    feats[:, 6] = diff.mean(axis=1)
    # 7: median abs diff
    feats[:, 7] = np.median(diff, axis=1)
    # 8: fraction of samples > 4 sd (spike count)
    feats[:, 8] = (np.abs(x) > 4.0).mean(axis=1)
    # 9: fraction of samples > 6 sd
    feats[:, 9] = (np.abs(x) > 6.0).mean(axis=1)
    # 10: autocorrelation at lag 1 (frequency)
    x_centered = x - x.mean(axis=1, keepdims=True)
    num = (x_centered[:, :-1] * x_centered[:, 1:]).sum(axis=1)
    den = (x_centered ** 2).sum(axis=1) + 1e-8
    feats[:, 10] = num / den
    # 11: half-window mean diff (level shift)
    feats[:, 11] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 12: half-window std diff
    feats[:, 12] = x[:, :32].std(axis=1) - x[:, 32:].std(axis=1)
    # 13: zero crossing rate (frequency)
    signs = np.sign(x)
    zc = (signs[:, :-1] * signs[:, 1:] < 0).sum(axis=1)
    feats[:, 13] = zc / 63.0
    # 14: skewness (spike asymmetry)
    m3 = ((x - x.mean(axis=1, keepdims=True)) ** 3).mean(axis=1)
    m2 = ((x - x.mean(axis=1, keepdims=True)) ** 2).mean(axis=1) + 1e-8
    feats[:, 14] = m3 / (m2 ** 1.5)
    # 15: kurtosis (spike heaviness)
    m4 = ((x - x.mean(axis=1, keepdims=True)) ** 4).mean(axis=1)
    feats[:, 15] = m4 / (m2 ** 2) - 3.0
    
    # Standardize features using training statistics
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    # Extract features
    Z = extract_features(X)
    n, k = Z.shape
    
    # Standardize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    
    rng = np.random.default_rng(SEED)
    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    
    # Adam state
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
            
            gradW = z.T @ grad + L2 * W
            gradb = grad.sum(axis=0)
            
            t += 1
            # Adam update
            mW = 0.9 * mW + 0.1 * gradW
            vW = 0.999 * vW + 0.001 * gradW * gradW
            mb = 0.9 * mb + 0.1 * gradb
            vb = 0.999 * vb + 0.001 * gradb * gradb
            
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    
    # Export weights: magic, d, k, C, mu[k], sd[k], W[k*C], b[C]
    # All float32 little-endian
    out = struct.pack("<4i", 0x46454C31, X.shape[1], k, C)  # magic FEL1
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlog infer: handcrafted features + logistic regression.
 * ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 64 || k != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (k + k + k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + k;
    const float *W = sd + k;
    const float *b = W + (long)k * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float logits[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        
        // Convert to float centered at 0, scaled ~[-8,8]
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        float sum_half1 = 0.0f, sum_half2 = 0.0f;
        float sum2_half1 = 0.0f, sum2_half2 = 0.0f;
        float max_diff = 0.0f, sum_diff = 0.0f;
        int spike4 = 0, spike6 = 0;
        float autocorr_num = 0.0f, autocorr_den = 0.0f;
        int zc = 0;
        float prev_sign = 0.0f;
        
        float xs[64];
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f * 8.0f;
            xs[j] = v;
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
            if (j < 32) { sum_half1 += v; sum2_half1 += v * v; }
            else { sum_half2 += v; sum2_half2 += v * v; }
            if (fabsf(v) > 4.0f) spike4++;
            if (fabsf(v) > 6.0f) spike6++;
            float sign = (v > 0) - (v < 0);
            if (j > 0) {
                float diff = fabsf(v - xs[j-1]);
                if (diff > max_diff) max_diff = diff;
                sum_diff += diff;
                autocorr_num += xs[j-1] * v;
                if (sign * prev_sign < 0) zc++;
            }
            autocorr_den += v * v;
            prev_sign = sign;
        }
        
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = sqrtf(var + 1e-8f);
        float mean1 = sum_half1 / 32.0f;
        float mean2 = sum_half2 / 32.0f;
        float var1 = sum2_half1 / 32.0f - mean1 * mean1;
        float var2 = sum2_half2 / 32.0f - mean2 * mean2;
        float std1 = sqrtf(var1 + 1e-8f);
        float std2 = sqrtf(var2 + 1e-8f);
        
        // Compute skewness and kurtosis
        float m3 = 0.0f, m4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xs[j] - mean;
            m3 += d * d * d;
            m4 += d * d * d * d;
        }
        m3 /= 64.0f;
        m4 /= 64.0f;
        float skew = m3 / (std * std * std + 1e-8f);
        float kurt = m4 / (var * var + 1e-8f) - 3.0f;
        
        // Features
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;
        feat[5] = max_diff;
        feat[6] = sum_diff / 63.0f;
        // median abs diff - approximate with mean for speed
        feat[7] = sum_diff / 63.0f;
        feat[8] = spike4 / 64.0f;
        feat[9] = spike6 / 64.0f;
        feat[10] = autocorr_num / (autocorr_den + 1e-8f);
        feat[11] = mean1 - mean2;
        feat[12] = std1 - std2;
        feat[13] = zc / 63.0f;
        feat[14] = skew;
        feat[15] = kurt;
        
        // Standardize
        for (int j = 0; j < 16; j++) {
            feat[j] = (feat[j] - mu[j]) / sd[j];
        }
        
        // Logistic regression
        logits[0] = b[0];
        logits[1] = b[1];
        for (int j = 0; j < 16; j++) {
            logits[0] += feat[j] * W[j * 2 + 0];
            logits[1] += feat[j] * W[j * 2 + 1];
        }
        
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```