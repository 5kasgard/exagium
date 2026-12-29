```hypothesis
Family: statfeat (statistical features + tiny MLP). The anomaly types (spike, level shift, frequency change) manifest clearly in low-order statistics of the 64-sample window: mean/shift, variance/kurtosis/spike, autocorrelation/derivative zero-crossings/frequency. A 12-feature vector (mean, var, skew, kurt, max, min, mean|diff1|, max|diff1|, mean|diff2|, zero-cross diff1, autocorr lag1, rms) captures these; a 1-hidden-layer MLP (16 ReLU) on top adds nonlinear separation. This should match feat-mlp accuracy (~0.986) at far lower cost (no per-byte tables, ~500 FLOPs/item).
```
```python
"""statfeat: statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (12): mean, var, skew, kurt, max, min, mean|diff1|, max|diff1|, mean|diff2|,
zero-cross(diff1), autocorr(lag1), rms. Hidden=16 ReLU. Adam lr=3e-3, L2=1e-4, batch=64.
Exports: magic, n_feat, H, C, feat_mean[12], feat_std[12], W1[12,16], b1[16], W2[16,2], b2[2] (float32 LE)."""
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


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> features (n, 12) float32"""
    n = X_bytes.shape[0]
    # Convert to float centered at -4..4: x = byte * 8/255 - 4
    X = X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0  # (n, 64)

    # Basic moments
    mean = X.mean(axis=1)
    var = X.var(axis=1)
    std = np.sqrt(var + 1e-8)
    centered = X - mean[:, None]
    skew = (centered ** 3).mean(axis=1) / (std ** 3)
    kurt = (centered ** 4).mean(axis=1) / (var ** 2) - 3.0

    # Min/max
    xmax = X.max(axis=1)
    xmin = X.min(axis=1)

    # First differences
    diff1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    mean_abs_diff1 = abs_diff1.mean(axis=1)
    max_abs_diff1 = abs_diff1.max(axis=1)

    # Second differences
    diff2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]  # (n, 62)
    mean_abs_diff2 = np.abs(diff2).mean(axis=1)

    # Zero crossings of diff1
    zc = ((diff1[:, 1:] * diff1[:, :-1]) < 0).sum(axis=1).astype(np.float32) / 62.0

    # Autocorrelation lag 1
    ac1 = (X[:, :-1] * X[:, 1:]).mean(axis=1) / (var + 1e-8)

    # RMS
    rms = np.sqrt((X ** 2).mean(axis=1))

    feats = np.column_stack([
        mean, var, skew, kurt, xmax, xmin,
        mean_abs_diff1, max_abs_diff1, mean_abs_diff2,
        zc, ac1, rms
    ]).astype(np.float32)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Extract features
    Z = extract_features(X_bytes)  # (n, 12)
    n, d = Z.shape
    assert d == 12

    # Standardize features on training data
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-8
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Init weights: He for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / d), (d, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # Backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, n_feat, H, C, feat_mean, feat_std, W1, b1, W2, b2
    magic = 0x53544631  # 'STF1'
    out = struct.pack("<4i", magic, d, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statfeat inference: ./infer weights.bin in.rec N
 * Features: 12 stats on 64-byte window. MLP: 12 -> 16 ReLU -> 2 linear. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 12 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expect = 16 + 4L * (2L * d + (long)d * H + H + (long)H * C + C);
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += d;
    const float *feat_std = p; p += d;
    const float *W1 = p; p += (long)d * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float: val = byte * 8/255 - 4
        float sum = 0, sum_sq = 0, sum_cu = 0, sum_4 = 0;
        float xmax = -1e9, xmin = 1e9;
        float prev = (xi[0] * 8.0f / 255.0f) - 4.0f;
        sum += prev; sum_sq += prev * prev; sum_cu += prev * prev * prev; sum_4 += prev * prev * prev * prev;
        if (prev > xmax) xmax = prev; if (prev < xmin) xmin = prev;

        float sum_abs_diff1 = 0, max_abs_diff1 = 0, sum_abs_diff2 = 0;
        float zc_count = 0, ac1_num = 0;
        float diff1_prev = 0;

        for (int j = 1; j < 64; j++) {
            float cur = (xi[j] * 8.0f / 255.0f) - 4.0f;
            sum += cur; sum_sq += cur * cur; sum_cu += cur * cur * cur; sum_4 += cur * cur * cur * cur;
            if (cur > xmax) xmax = cur; if (cur < xmin) xmin = cur;

            float diff1 = cur - prev;
            float ad1 = fabsf(diff1);
            sum_abs_diff1 += ad1;
            if (ad1 > max_abs_diff1) max_abs_diff1 = ad1;
            ac1_num += prev * cur;

            if (j >= 2) {
                float diff2 = cur - 2 * prev + (xi[j-2] * 8.0f / 255.0f - 4.0f);
                sum_abs_diff2 += fabsf(diff2);
            }
            if (j >= 2) {
                float diff1_curr = diff1;
                if (diff1_curr * diff1_prev < 0) zc_count += 1.0f;
                diff1_prev = diff1_curr;
            } else if (j == 1) {
                diff1_prev = diff1;
            }
            prev = cur;
        }

        float mean = sum / 64.0f;
        float var = sum_sq / 64.0f - mean * mean;
        if (var < 1e-8f) var = 1e-8f;
        float std = sqrtf(var);
        float skew = (sum_cu / 64.0f - 3 * mean * var - mean * mean * mean) / (std * std * std);
        float kurt = (sum_4 / 64.0f - 4 * mean * (sum_cu / 64.0f) + 6 * mean * mean * var + 3 * mean * mean * mean * mean) / (var * var) - 3.0f;

        feat[0] = (mean - feat_mean[0]) / feat_std[0];
        feat[1] = (var - feat_mean[1]) / feat_std[1];
        feat[2] = (skew - feat_mean[2]) / feat_std[2];
        feat[3] = (kurt - feat_mean[3]) / feat_std[3];
        feat[4] = (xmax - feat_mean[4]) / feat_std[4];
        feat[5] = (xmin - feat_mean[5]) / feat_std[5];
        feat[6] = (sum_abs_diff1 / 63.0f - feat_mean[6]) / feat_std[6];
        feat[7] = (max_abs_diff1 - feat_mean[7]) / feat_std[7];
        feat[8] = (sum_abs_diff2 / 62.0f - feat_mean[8]) / feat_std[8];
        feat[9] = (zc_count / 62.0f - feat_mean[9]) / feat_std[9];
        feat[10] = (ac1_num / 63.0f / var - feat_mean[10]) / feat_std[10];
        feat[11] = (sqrtf(sum_sq / 64.0f) - feat_mean[11]) / feat_std[11];

        // Hidden layer: 12 -> 16 ReLU
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < d; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // Output layer: 16 -> 2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```