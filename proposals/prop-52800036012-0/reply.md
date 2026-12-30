```hypothesis
Family label-tsfeat extracts 7 handcrafted time-series features (mean, std, max |Δ|, max |Δ²|, zero-crossing rate, autocorr lag 1/2) and trains a logistic regression. These features directly target the injected anomalies (spike → max |Δ|, level shift → max |Δ²|, frequency change → zero-crossing rate and autocorr). Inference adds only ~7×64 FLOPs per item. If dev accuracy ≤ 0.97 (linear’s 0.9695), the feature set is insufficient.
```

```python
"""label-tsfeat: time-series features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # "TSFL"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8
    x = x.astype(np.float32)
    mean = x.mean()
    std = x.std()
    diff = x[1:] - x[:-1]
    max_abs_diff = np.abs(diff).max()
    diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
    max_abs_diff2 = np.abs(diff2).max()
    sign = np.sign(diff)
    zc = ((sign[1:] * sign[:-1]) < 0).sum()
    zc_rate = zc / (len(diff) - 1) if len(diff) > 1 else 0.0
    xc = x - mean
    denom = (xc * xc).sum()
    if denom > 0:
        ac1 = (xc[:-1] * xc[1:]).sum() / denom
        ac2 = (xc[:-2] * xc[2:]).sum() / denom
    else:
        ac1 = ac2 = 0.0
    return np.array([mean, std, max_abs_diff, max_abs_diff2, zc_rate, ac1, ac2], np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # feature extraction
    F = 7
    X_feat = np.zeros((n, F), np.float32)
    for i in range(n):
        X_feat[i] = extract_features(X_bytes[i])

    # z-score features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_feat = (X_feat - feat_mean) / feat_std

    # logistic regression (linear)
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
            z, yy = X_feat[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<3i", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N */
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
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);

    float max_abs_diff = 0.0f;
    float diff[63];
    for (int i = 0; i < 63; i++) {
        float d = x[i + 1] - x[i];
        diff[i] = d;
        float ad = fabsf(d);
        if (ad > max_abs_diff) max_abs_diff = ad;
    }

    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = x[i + 2] - 2.0f * x[i + 1] + x[i];
        float ad2 = fabsf(d2);
        if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
    }

    int zc = 0;
    for (int i = 0; i < 62; i++) {
        if (diff[i] * diff[i + 1] < 0.0f) zc++;
    }
    float zc_rate = (63 > 1) ? (float)zc / 62.0f : 0.0f;

    float ac1 = 0.0f, ac2 = 0.0f;
    if (var > 0.0f) {
        float sum1 = 0.0f, sum2 = 0.0f;
        for (int i = 0; i < 63; i++) sum1 += (x[i] - mean) * (x[i + 1] - mean);
        for (int i = 0; i < 62; i++) sum2 += (x[i] - mean) * (x[i + 2] - mean);
        ac1 = sum1 / var;
        ac2 = sum2 / var;
    }

    feat[0] = mean;
    feat[1] = std;
    feat[2] = max_abs_diff;
    feat[3] = max_abs_diff2;
    feat[4] = zc_rate;
    feat[5] = ac1;
    feat[6] = ac2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x5453464C) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 7 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    size_t expected = 12 + (size_t)F * 4 * 2 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[7], norm_feat[7], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int j = 0; j < F; j++) norm_feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) s += norm_feat[j] * W[(size_t)j * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```