```hypothesis
Family: label-featlin (feature-based linear model).  
Why: The anomaly windows are noisy sinusoids with random phase; per-position linear models (label-linear) cannot generalize across phases. Handcrafted features (moments, differences, autocorrelations, spectral projections) are phase-invariant and directly target the injected anomalies (spike, level shift, frequency change). A logistic regression on these features should detect anomalies more accurately than a positional linear model.  
Falsification: If dev accuracy does not exceed label-linear by at least 1% (absolute), the feature set is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(arr):
    return (arr.astype(np.float64) / 255.0) * 8.0 - 4.0


def compute_features(X):
    n = X.shape[0]
    feats = []
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    feats.append(mean)                           # 0 mean
    feats.append(std)                            # 1 std
    feats.append(X.min(axis=1))                  # 2 min
    feats.append(X.max(axis=1))                  # 3 max
    feats.append(X.max(axis=1) - X.min(axis=1))  # 4 range
    diff1 = np.abs(np.diff(X, axis=1))
    feats.append(diff1.mean(axis=1))             # 5 mean |diff1|
    feats.append(diff1.max(axis=1))              # 6 max |diff1|
    diff2 = np.diff(X, n=2, axis=1)
    feats.append(np.abs(diff2).mean(axis=1))     # 7 mean |diff2|
    feats.append(np.abs(diff2).max(axis=1))      # 8 max |diff2|
    xc = X - mean[:, None]
    denom = (xc**2).sum(axis=1)
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / denom
    feats.append(ac1)                            # 9 autocorr lag1
    ac2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / denom
    feats.append(ac2)                            # 10 autocorr lag2
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1) / 63.0
    feats.append(zc)                             # 11 zero-crossing rate
    skew = ((xc / std[:, None])**3).mean(axis=1)
    feats.append(skew)                           # 12 skewness
    kurt = ((xc / std[:, None])**4).mean(axis=1) - 3
    feats.append(kurt)                           # 13 kurtosis
    t = np.arange(64)
    for k in range(1, 5):
        sin_basis = np.sin(2 * np.pi * k * t / 64)
        cos_basis = np.cos(2 * np.pi * k * t / 64)
        feats.append((X * sin_basis).mean(axis=1))  # 14,16,18,20 sin proj
        feats.append((X * cos_basis).mean(axis=1))  # 15,17,19,21 cos proj
    feats.append((diff1**2).sum(axis=1))         # 22 high-freq energy
    feats.append(np.abs(X).max(axis=1))          # 23 max absolute value
    outliers = (np.abs(xc) > 3 * std[:, None]).sum(axis=1)
    feats.append(outliers)                       # 24 outlier count
    return np.column_stack(feats)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = dequantize(X_bytes)
    F = compute_features(X)
    mean_f = F.mean(axis=0)
    std_f = F.std(axis=0)
    std_f[std_f == 0] = 1.0
    Z = (F - mean_f) / std_f
    n, d = Z.shape
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (C, d)).astype(np.float64)
    b = np.zeros(C, dtype=np.float64)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad = probs
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
            grad += L2 * W
            grad_W = grad.T @ z
            grad_b = grad.sum(axis=0)
            t += 1
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            lr_t = LR * math.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            W -= lr_t * mW / (np.sqrt(vW) + 1e-8)
            b -= lr_t * mb / (np.sqrt(vb) + 1e-8)
    magic = 0x46454C4E
    out = struct.pack("<3i", magic, d, C)
    out += mean_f.astype(np.float32).tobytes()
    out += std_f.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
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

static void compute_features(const float *x, float *feat) {
    float mean = 0.0f, std = 0.0f, minv = x[0], maxv = x[0];
    for (int i = 0; i < 64; i++) {
        mean += x[i];
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    mean /= 64.0f;
    for (int i = 0; i < 64; i++) std += (x[i] - mean) * (x[i] - mean);
    std = sqrtf(std / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float diff1_sum = 0.0f, diff1_max = 0.0f;
    float diff2_sum = 0.0f, diff2_max = 0.0f;
    float ac1_num = 0.0f, ac2_num = 0.0f, denom = 0.0f;
    float zc = 0.0f, skew = 0.0f, kurt = 0.0f;
    float sin_proj[4] = {0}, cos_proj[4] = {0};
    float high_freq = 0.0f, max_abs = 0.0f, outliers = 0.0f;

    for (int i = 0; i < 64; i++) {
        float xc = x[i] - mean;
        denom += xc * xc;
        float abs_x = fabsf(x[i]);
        if (abs_x > max_abs) max_abs = abs_x;
        if (fabsf(xc) > 3.0f * std) outliers += 1.0f;

        if (i < 63) {
            float d1 = x[i+1] - x[i];
            float ad1 = fabsf(d1);
            diff1_sum += ad1;
            if (ad1 > diff1_max) diff1_max = ad1;
            high_freq += d1 * d1;
            ac1_num += xc * (x[i+1] - mean);
            if (xc * (x[i+1] - mean) < 0) zc += 1.0f;
        }
        if (i < 62) {
            float d2 = x[i+2] - 2*x[i+1] + x[i];
            float ad2 = fabsf(d2);
            diff2_sum += ad2;
            if (ad2 > diff2_max) diff2_max = ad2;
            ac2_num += xc * (x[i+2] - mean);
        }
        for (int k = 0; k < 4; k++) {
            float angle = 2 * M_PI * (k+1) * i / 64;
            sin_proj[k] += x[i] * sinf(angle);
            cos_proj[k] += x[i] * cosf(angle);
        }
        float norm = xc / std;
        skew += norm * norm * norm;
        kurt += norm * norm * norm * norm;
    }
    zc /= 63.0f;
    skew /= 64.0f;
    kurt = kurt / 64.0f - 3.0f;
    for (int k = 0; k < 4; k++) {
        sin_proj[k] /= 64.0f;
        cos_proj[k] /= 64.0f;
    }

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;
    feat[5] = diff1_sum / 63.0f;
    feat[6] = diff1_max;
    feat[7] = diff2_sum / 62.0f;
    feat[8] = diff2_max;
    feat[9] = (denom != 0) ? ac1_num / denom : 0;
    feat[10] = (denom != 0) ? ac2_num / denom : 0;
    feat[11] = zc;
    feat[12] = skew;
    feat[13] = kurt;
    feat[14] = sin_proj[0];
    feat[15] = cos_proj[0];
    feat[16] = sin_proj[1];
    feat[17] = cos_proj[1];
    feat[18] = sin_proj[2];
    feat[19] = cos_proj[2];
    feat[20] = sin_proj[3];
    feat[21] = cos_proj[3];
    feat[22] = high_freq;
    feat[23] = max_abs;
    feat[24] = outliers;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454C4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    long expected = 12 + 4L * nfeat * 2 + 4L * C * nfeat + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean_f = (const float *)(hd + 3);
    const float *std_f = mean_f + nfeat;
    const float *W = std_f + nfeat;
    const float *b = W + (long)C * nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *logits = malloc(sizeof(float) * C);
    float xf[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        compute_features(xf, feat);
        for (int f = 0; f < nfeat; f++) {
            feat[f] = (feat[f] - mean_f[f]) / std_f[f];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < nfeat; f++) sum += feat[f] * W[(long)c * nfeat + f];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```