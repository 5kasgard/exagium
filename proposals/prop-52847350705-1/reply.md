```hypothesis
Family: anostat (anomaly statistics). Hand-crafted features (mean, variance, roughness, autocorrelations, spike counts) directly target the three anomaly types (spike ±8σ, level shift +6σ, frequency change) in 64-sample quantized sinusoids. A 10-feature logistic regression should exceed label-linear's 0.9695 by capturing window-level statistics rather than per-byte patterns, while running far faster than CNN/MLP baselines. Failure: dev accuracy <0.97 or inference cost >10k instructions/item.
```
```python
"""anostat: statistical features + logistic regression for anomaly detection.
Features (10): mean, variance, max, min, range, roughness, acf1, acf2, high_spike_cnt, low_spike_cnt.
Dequantize: x = (byte/255)*8 - 4. Train: z-score features, Adam lr=3e-3 L2=1e-4, 64 batch, ceil(600k/n) epochs.
Export: magic 0x414E4F53, version, F=10, C=2, float32 feature_mean[F], feature_std[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F53  # 'ANOS'
F, C = 10, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32 features."""
    n = X_bytes.shape[0]
    # Dequantize to float32: x = (b/255)*8 - 4
    x = (X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0)
    feats = np.zeros((n, F), dtype=np.float32)

    # Mean, variance
    mean = x.mean(axis=1)
    var = x.var(axis=1)
    feats[:, 0] = mean
    feats[:, 1] = var

    # Max, min, range
    x_max = x.max(axis=1)
    x_min = x.min(axis=1)
    feats[:, 2] = x_max
    feats[:, 3] = x_min
    feats[:, 4] = x_max - x_min

    # Roughness: sum of squared consecutive differences
    diff = x[:, 1:] - x[:, :-1]
    feats[:, 5] = (diff * diff).sum(axis=1)

    # Autocorrelation lag 1 and 2
    # acf_k = sum(x[i]*x[i-k]) / sum(x^2)
    x_sq_sum = (x * x).sum(axis=1)
    acf1 = (x[:, 1:] * x[:, :-1]).sum(axis=1) / (x_sq_sum + 1e-8)
    acf2 = (x[:, 2:] * x[:, :-2]).sum(axis=1) / (x_sq_sum + 1e-8)
    feats[:, 6] = acf1
    feats[:, 7] = acf2

    # Spike counts: > mean + 3*std, < mean - 3*std
    std = np.sqrt(var + 1e-8)
    hi_thresh = mean + 3.0 * std
    lo_thresh = mean - 3.0 * std
    # Broadcast thresholds to (n, 64)
    hi = (x > hi_thresh[:, None]).sum(axis=1)
    lo = (x < lo_thresh[:, None]).sum(axis=1)
    feats[:, 8] = hi.astype(np.float32)
    feats[:, 9] = lo.astype(np.float32)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X_bytes)  # (n, F)
    n, d = Z.shape
    assert d == F

    # Z-score features using training statistics
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    # Logistic regression: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, version, F, C, f_mean[F], f_std[F], W[F*C], b[C]
    out = struct.pack("<4I", MAGIC, 1, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anostat infer: statistical features + logistic regression.
 * ./infer weights.bin in.rec N  -> writes N records (1 byte each: class 0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F53 || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int F = hd[2], C = hd[3];
    if (F != 10 || C != 2) { fprintf(stderr, "bad weights F=%d C=%d\n", F, C); return 3; }
    long expected = 16 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(wb + 16);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], zfeat[10], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize and compute features
        float sum = 0.0f, sum_sq = 0.0f;
        float xmax = -1e9f, xmin = 1e9f;
        float prev = (xi[0] * (8.0f / 255.0f) - 4.0f);
        sum += prev; sum_sq += prev * prev;
        if (prev > xmax) xmax = prev;
        if (prev < xmin) xmin = prev;

        float roughness = 0.0f;
        float acf1_num = 0.0f, acf2_num = 0.0f;
        float x_im2 = 0.0f, x_im1 = prev;

        for (int j = 1; j < 64; j++) {
            float cur = (xi[j] * (8.0f / 255.0f) - 4.0f);
            sum += cur; sum_sq += cur * cur;
            if (cur > xmax) xmax = cur;
            if (cur < xmin) xmin = cur;

            float diff = cur - x_im1;
            roughness += diff * diff;

            acf1_num += cur * x_im1;
            if (j >= 2) acf2_num += cur * x_im2;

            x_im2 = x_im1;
            x_im1 = cur;
        }

        float mean = sum / 64.0f;
        float var = sum_sq / 64.0f - mean * mean;
        if (var < 0) var = 0;
        float std = sqrtf(var + 1e-8f);

        feat[0] = mean;
        feat[1] = var;
        feat[2] = xmax;
        feat[3] = xmin;
        feat[4] = xmax - xmin;
        feat[5] = roughness;
        feat[6] = (sum_sq > 1e-8f) ? acf1_num / sum_sq : 0.0f;
        feat[7] = (sum_sq > 1e-8f) ? acf2_num / sum_sq : 0.0f;

        // Spike counts
        float hi_thresh = mean + 3.0f * std;
        float lo_thresh = mean - 3.0f * std;
        int hi_cnt = 0, lo_cnt = 0;
        for (int j = 0; j < 64; j++) {
            float cur = (xi[j] * (8.0f / 255.0f) - 4.0f);
            if (cur > hi_thresh) hi_cnt++;
            if (cur < lo_thresh) lo_cnt++;
        }
        feat[8] = (float)hi_cnt;
        feat[9] = (float)lo_cnt;

        // Normalize
        for (int f = 0; f < F; f++) {
            zfeat[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        // Logistic regression: logits = zfeat @ W + b
        logits[0] = b[0];
        logits[1] = b[1];
        for (int f = 0; f < F; f++) {
            logits[0] += zfeat[f] * W[f * C + 0];
            logits[1] += zfeat[f] * W[f * C + 1];
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```