```hypothesis
Family: label-anomfeat (feature-based anomaly detector).
Why: The anomalies (spike, level shift, frequency change) produce distinct statistical signatures in 64-sample windows. Handcrafted features (mean, variance, differences, zero-crossings, half-window statistics) capture these efficiently. A small MLP on these features should outperform raw-byte linear model with far fewer parameters and lower inference cost.
Failure indicator: If dev accuracy does not exceed label-linear by at least 1% or if inference cost per item exceeds label-linear.
```
```python
"""Feature-based anomaly detector: train.py
Extracts 13 statistical features per 64-byte window, standardizes them, trains a small MLP (one hidden layer).
Exports weights.bin with magic 0x4D4F4E41, F, H, C, feature means/stds, then model weights (W1,b1,W2,b2)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 13) float64 features"""
    n = X.shape[0]
    feats = np.zeros((n, 13), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std (population)
    feats[:, 1] = x.std(axis=1, ddof=0)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # 4: sum of absolute first differences
    diff = np.abs(np.diff(x, axis=1))
    feats[:, 4] = diff.sum(axis=1)
    # 5: max absolute first difference
    feats[:, 5] = diff.max(axis=1)
    # 6: zero crossings (after subtracting mean)
    xc = x - feats[:, 0:1]
    signs = np.sign(xc)
    zero_cross = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    feats[:, 6] = zero_cross
    # 7: autocorrelation at lag 1 (normalized)
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc**2).sum(axis=1) + 1e-8
    feats[:, 7] = num / den
    # 8: mean first half
    feats[:, 8] = x[:, :32].mean(axis=1)
    # 9: mean second half
    feats[:, 9] = x[:, 32:].mean(axis=1)
    # 10: variance first half
    feats[:, 10] = x[:, :32].var(axis=1, ddof=0)
    # 11: variance second half
    feats[:, 11] = x[:, 32:].var(axis=1, ddof=0)
    # 12: sum of squares of second differences
    sec_diff = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    feats[:, 12] = (sec_diff**2).sum(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    feats = extract_features(X_bytes)  # (n, 13)
    n, F = feats.shape

    # Standardize features
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0, ddof=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((feats - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = H if H else C
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (F, W)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0)
                ]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin
    # magic, F, H, C
    out = struct.pack("<4i", 0x4D4F4E41, F, H, C)
    # feature means and stds (float32)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    # model weights
    out += params[0].astype("<f4").tobytes()  # W1
    out += params[1].astype("<f4").tobytes()  # b1
    if H:
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Feature-based anomaly detector: ./infer weights.bin in.rec N
 * Computes 13 features per 64-byte window, normalizes, runs MLP (or linear), outputs class byte. */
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

/* Compute 13 features from 64 bytes (uint8_t). */
static void compute_features(const unsigned char *x, float *feat) {
    double sum = 0.0, sum_sq = 0.0;
    double max_v = -1.0, min_v = 256.0;
    for (int i = 0; i < 64; i++) {
        double v = x[i];
        sum += v;
        sum_sq += v * v;
        if (v > max_v) max_v = v;
        if (v < min_v) min_v = v;
    }
    double mean = sum / 64.0;
    double variance = sum_sq / 64.0 - mean * mean;
    if (variance < 0) variance = 0;
    double std = sqrt(variance);

    // feat[0] = mean
    feat[0] = (float)mean;
    // feat[1] = std
    feat[1] = (float)std;
    // feat[2] = max
    feat[2] = (float)max_v;
    // feat[3] = min
    feat[3] = (float)min_v;

    // first differences
    double sum_abs_diff = 0.0;
    double max_abs_diff = 0.0;
    double prev = x[0];
    for (int i = 1; i < 64; i++) {
        double d = x[i] - prev;
        double ad = fabs(d);
        sum_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
        prev = x[i];
    }
    feat[4] = (float)sum_abs_diff;
    feat[5] = (float)max_abs_diff;

    // zero crossings (after subtracting mean)
    int zero_cross = 0;
    double prev_sign = (x[0] - mean) >= 0 ? 1.0 : -1.0;
    for (int i = 1; i < 64; i++) {
        double cur_sign = (x[i] - mean) >= 0 ? 1.0 : -1.0;
        if (prev_sign * cur_sign < 0) zero_cross++;
        prev_sign = cur_sign;
    }
    feat[6] = (float)zero_cross;

    // autocorrelation lag 1
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 63; i++) {
        double xi = x[i] - mean;
        double xi1 = x[i+1] - mean;
        num += xi * xi1;
        den += xi * xi;
    }
    feat[7] = (float)(num / (den + 1e-8));

    // half-window stats
    double sum_first = 0.0, sum_sq_first = 0.0;
    double sum_second = 0.0, sum_sq_second = 0.0;
    for (int i = 0; i < 32; i++) {
        double v = x[i];
        sum_first += v;
        sum_sq_first += v * v;
    }
    for (int i = 32; i < 64; i++) {
        double v = x[i];
        sum_second += v;
        sum_sq_second += v * v;
    }
    feat[8] = (float)(sum_first / 32.0);
    feat[9] = (float)(sum_second / 32.0);
    double var_first = sum_sq_first / 32.0 - feat[8] * feat[8];
    double var_second = sum_sq_second / 32.0 - feat[9] * feat[9];
    if (var_first < 0) var_first = 0;
    if (var_second < 0) var_second = 0;
    feat[10] = (float)var_first;
    feat[11] = (float)var_second;

    // sum of squares of second differences
    double sum_sq_sec_diff = 0.0;
    for (int i = 0; i < 62; i++) {
        double d = x[i+2] - 2.0 * x[i+1] + x[i];
        sum_sq_sec_diff += d * d;
    }
    feat[12] = (float)sum_sq_sec_diff;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C != 2 || F != 13) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight file size:
    // 16 (header) + 4*F*2 (means+stds) + 4*(F*W + W + (H? H*C + C : 0))
    long expected = 16 + 4L * F * 2 + 4L * ( (long)F * W + W + (H ? (long)H * C + C : 0) );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *norm_feat = malloc(sizeof(float) * F);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        // Normalize
        for (int j = 0; j < F; j++) {
            norm_feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // Forward pass
        if (H) {
            // hidden = ReLU(norm_feat * W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < F; j++) sum += norm_feat[j] * W1[(long)j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden * W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = norm_feat * W1 + b1 (W1 is F x C, b1 is C)
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < F; j++) sum += norm_feat[j] * W1[(long)j * C + c];
                logits[c] = sum;
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(feat); free(norm_feat); free(hidden); free(logits);
    return 0;
}
```