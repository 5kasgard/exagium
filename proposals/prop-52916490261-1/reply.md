```hypothesis
We propose a feature-based logistic regression model (family `label-sinfeat`) that extracts 10 handcrafted features from the 64-sample window (mean, std, min, max, mean/max absolute first/second differences, autocorrelation at lag 1, zero-crossing rate). These features are designed to capture the injected anomalies (spikes, level shifts, frequency changes) in noisy sinusoids. The model is trained with Adam and L2 regularization, similar to label-linear, but operates on a low-dimensional feature space, making inference extremely fast (only ~10 features per item). If the dev accuracy does not exceed label-linear's ~0.9695, or if the feature engineering fails to capture the anomalies, the model will not beat the baseline.
```

```python
"""Feature-based logistic regression for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (10): mean, std, min, max, mean_abs_diff, max_abs_diff,
               mean_abs_second_diff, max_abs_second_diff, autocorr_lag1, zero_crossing_rate.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic seed=1, single thread.
Weights format: magic 0x53494E46, int32 d, F, C; float32 mean[F], std[F]; float32 W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 10  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, d) uint8
    n, d = X.shape
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: min
    feats[:, 2] = x.min(axis=1)
    # 3: max
    feats[:, 3] = x.max(axis=1)
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, d-1)
    abs_diff = np.abs(diff)
    # 4: mean absolute first difference
    feats[:, 4] = abs_diff.mean(axis=1)
    # 5: max absolute first difference
    feats[:, 5] = abs_diff.max(axis=1)
    # second differences
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, d-2)
    abs_diff2 = np.abs(diff2)
    # 6: mean absolute second difference
    feats[:, 6] = abs_diff2.mean(axis=1)
    # 7: max absolute second difference
    feats[:, 7] = abs_diff2.max(axis=1)
    # 8: autocorrelation at lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    feats[:, 8] = np.where(den > 0, num / den, 0.0)
    # 9: zero crossing rate (relative to mean)
    signs = np.sign(xm)
    # ignore zeros (sign=0) by treating them as previous sign? Simpler: count sign changes where product < 0
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    feats[:, 9] = zc / (d - 1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features
    Z = compute_features(X_bytes)  # (n, F)
    # Normalize features using training statistics
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z_norm = (Z - mean) / std

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            # Softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, F, C; mean[F], std[F]; W[F][C] (row-major), b[C]
    magic = 0x53494E46  # "SINF"
    header = struct.pack("<4i", magic, d, F, C)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    body += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Feature-based logistic regression for anomaly detection: ./infer weights.bin in.rec N
 * Input record: d bytes (quantized sinusoid window). Output: one byte class (0 or 1).
 * Weights format: magic 0x53494E46, int32 d, F, C; float32 mean[F], std[F]; float32 W[F][C], b[C]. */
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

static void compute_features(const unsigned char *x, int d, float *feat) {
    // Convert to float
    float sum = 0.0f, sum_sq = 0.0f;
    float min_v = 255.0f, max_v = 0.0f;
    for (int i = 0; i < d; i++) {
        float v = (float)x[i];
        sum += v;
        sum_sq += v * v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    float mean = sum / d;
    float var = sum_sq / d - mean * mean;
    float std = var > 0.0f ? sqrtf(var) : 0.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = min_v;
    feat[3] = max_v;

    // First differences
    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f;
    float prev = (float)x[0];
    for (int i = 1; i < d; i++) {
        float cur = (float)x[i];
        float diff = cur - prev;
        float adiff = fabsf(diff);
        mean_abs_diff += adiff;
        if (adiff > max_abs_diff) max_abs_diff = adiff;
        prev = cur;
    }
    mean_abs_diff /= (d - 1);
    feat[4] = mean_abs_diff;
    feat[5] = max_abs_diff;

    // Second differences
    float mean_abs_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    // We need diff array; recompute or store. Since d=64, we can store.
    float diffs[63];
    prev = (float)x[0];
    for (int i = 1; i < d; i++) {
        float cur = (float)x[i];
        diffs[i - 1] = cur - prev;
        prev = cur;
    }
    for (int i = 1; i < d - 1; i++) {
        float diff2 = diffs[i] - diffs[i - 1];
        float adiff2 = fabsf(diff2);
        mean_abs_diff2 += adiff2;
        if (adiff2 > max_abs_diff2) max_abs_diff2 = adiff2;
    }
    mean_abs_diff2 /= (d - 2);
    feat[6] = mean_abs_diff2;
    feat[7] = max_abs_diff2;

    // Autocorrelation at lag 1
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < d - 1; i++) {
        float xm1 = (float)x[i] - mean;
        float xm2 = (float)x[i + 1] - mean;
        num += xm1 * xm2;
        den += xm1 * xm1;
    }
    // Add last term for den
    den += ((float)x[d - 1] - mean) * ((float)x[d - 1] - mean);
    feat[8] = (den > 0.0f) ? num / den : 0.0f;

    // Zero crossing rate (relative to mean)
    int zc = 0;
    float prev_sign = 0.0f;
    for (int i = 0; i < d; i++) {
        float v = (float)x[i] - mean;
        float sign = (v > 0) ? 1.0f : ((v < 0) ? -1.0f : 0.0f);
        if (i > 0 && sign != 0.0f && prev_sign != 0.0f && sign != prev_sign) {
            zc++;
        }
        if (sign != 0.0f) prev_sign = sign;
    }
    feat[9] = (float)zc / (d - 1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53494E46) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (C < 1 || C > 256 || F != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)F * 2 * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], feat_norm[10], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d, feat);
        for (int f = 0; f < F; f++) {
            float s = std[f];
            feat_norm[f] = (feat[f] - mean[f]) / (s > 1e-6f ? s : 1e-6f);
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) {
                sum += feat_norm[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```