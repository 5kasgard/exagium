```hypothesis
Family: label-anomfeat (anomaly-specific features + logistic regression).
Why: The anomalies (spike, level shift, freq change) create distinct statistical signatures in 64-sample windows.
Hand-crafted features (moments, differences, autocorr, outlier counts) capture these with 14 scalars,
making a tiny linear model sufficient. This avoids the cost of CNNs (51k insn) while exceeding linear-on-bytes (0.9695).
Failure sign: dev accuracy <= 0.970 (no better than label-linear) or feature computation bugs causing mismatch.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT = 14
MAGIC = 0x4D4F4E41  # 'ANOM' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):  # x: uint8[64]
    f = x.astype(np.float32)
    n = 64
    mean = f.mean()
    var = f.var()
    std = math.sqrt(var) if var > 0 else 0.0
    min_v = f.min()
    max_v = f.max()
    diff1 = np.diff(f)
    mean_abs_diff1 = np.abs(diff1).mean()
    max_abs_diff1 = np.abs(diff1).max()
    diff2 = np.diff(f, n=2)
    mean_abs_diff2 = np.abs(diff2).mean()
    centered = f - mean
    if std > 0:
        ac1 = np.sum(centered[:-1] * centered[1:]) / 63 / var
        ac2 = np.sum(centered[:-2] * centered[2:]) / 62 / var
        outlier_2sd = np.sum(np.abs(centered) > 2 * std)
        outlier_3sd = np.sum(np.abs(centered) > 3 * std)
        skew = np.sum(centered**3) / n / (std**3)
        kurt = np.sum(centered**4) / n / (var**2) - 3
        hf_ratio = np.sum(diff2**2) / np.sum(centered**2)
    else:
        ac1 = ac2 = 0.0
        outlier_2sd = outlier_3sd = 0.0
        skew = kurt = 0.0
        hf_ratio = 0.0
    return np.array([mean, var, min_v, max_v, mean_abs_diff1, max_abs_diff1,
                     mean_abs_diff2, ac1, ac2, outlier_2sd, outlier_3sd, skew, kurt, hf_ratio], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]
    X = np.stack([compute_features(X_raw[i]) for i in range(n)])
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (X - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, C)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    out = struct.pack("<4i", MAGIC, NFEAT, 0, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];
    float sum = 0, sum_sq = 0, min_v = 255, max_v = 0;
    for (int i = 0; i < 64; i++) {
        sum += f[i];
        sum_sq += f[i] * f[i];
        if (f[i] < min_v) min_v = f[i];
        if (f[i] > max_v) max_v = f[i];
    }
    float mean = sum / 64.0f;
    float var = sum_sq / 64.0f - mean * mean;
    if (var < 0) var = 0;
    float std = sqrtf(var);
    float sum_abs_diff1 = 0, max_abs_diff1 = 0;
    for (int i = 0; i < 63; i++) {
        float d = f[i+1] - f[i];
        float ad = fabsf(d);
        sum_abs_diff1 += ad;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    float mean_abs_diff1 = sum_abs_diff1 / 63.0f;
    float sum_abs_diff2 = 0, sum_sq_diff2 = 0;
    for (int i = 0; i < 62; i++) {
        float d2 = f[i+2] - 2.0f*f[i+1] + f[i];
        sum_abs_diff2 += fabsf(d2);
        sum_sq_diff2 += d2 * d2;
    }
    float mean_abs_diff2 = sum_abs_diff2 / 62.0f;
    float centered[64];
    for (int i = 0; i < 64; i++) centered[i] = f[i] - mean;
    float ac1 = 0, ac2 = 0, outlier_2sd = 0, outlier_3sd = 0, skew = 0, kurt = 0, hf_ratio = 0;
    if (std > 0) {
        for (int i = 0; i < 63; i++) ac1 += centered[i] * centered[i+1];
        ac1 /= 63.0f * var;
        for (int i = 0; i < 62; i++) ac2 += centered[i] * centered[i+2];
        ac2 /= 62.0f * var;
        float two_std = 2.0f * std, three_std = 3.0f * std;
        for (int i = 0; i < 64; i++) {
            float a = fabsf(centered[i]);
            if (a > two_std) outlier_2sd += 1.0f;
            if (a > three_std) outlier_3sd += 1.0f;
            skew += centered[i] * centered[i] * centered[i];
            kurt += centered[i] * centered[i] * centered[i] * centered[i];
        }
        skew /= 64.0f * std * std * std;
        kurt = kurt / (64.0f * var * var) - 3.0f;
        float sum_centered_sq = 0;
        for (int i = 0; i < 64; i++) sum_centered_sq += centered[i] * centered[i];
        if (sum_centered_sq > 0) hf_ratio = sum_sq_diff2 / sum_centered_sq;
    }
    feat[0] = mean; feat[1] = var; feat[2] = min_v; feat[3] = max_v;
    feat[4] = mean_abs_diff1; feat[5] = max_abs_diff1; feat[6] = mean_abs_diff2;
    feat[7] = ac1; feat[8] = ac2; feat[9] = outlier_2sd; feat[10] = outlier_3sd;
    feat[11] = skew; feat[12] = kurt; feat[13] = hf_ratio;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || H != 0 || nfeat != NFEAT) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (nfeat * 2 + nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + nfeat;
    const float *W = feat_std + nfeat;
    const float *b = W + nfeat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], z[14], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < nfeat; j++) z[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < nfeat; j++) {
            score[0] += z[j] * W[j * C + 0];
            score[1] += z[j] * W[j * C + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```