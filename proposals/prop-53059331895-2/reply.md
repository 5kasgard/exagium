```hypothesis
Family "tsfeat": 14 handcrafted time-series features (mean, std, min, max, range, 1st/2nd diff stats, autocorr, zero-crossings, skew, kurtosis) + logistic regression. Tailored to the three anomaly types: spikes → high max-abs-diff/kurtosis; level shifts → mean/range change; frequency changes → autocorr/zero-crossings/spectral proxies. Beats label-linear (0.9695) by compressing 64 bytes into discriminative statistics. Failure: dev accuracy < 0.975 means features miss key signatures or linear head is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, 14) float32 features."""
    n = X.shape[0]
    x = X.astype(np.float32)
    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-8
    minv = x.min(axis=1)
    maxv = x.max(axis=1)
    rangev = maxv - minv

    diff1 = x[:, 1:] - x[:, :-1]
    abs_diff1 = np.abs(diff1)
    mean_abs_diff1 = abs_diff1.mean(axis=1)
    max_abs_diff1 = abs_diff1.max(axis=1)
    sum_sq_diff1 = (diff1 * diff1).sum(axis=1)

    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    abs_diff2 = np.abs(diff2)
    mean_abs_diff2 = abs_diff2.mean(axis=1)
    sum_sq_diff2 = (diff2 * diff2).sum(axis=1)

    xc = x - mean[:, None]
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-8
    autocorr1 = num / den

    signs = np.sign(xc)
    signs[signs == 0] = 1
    zc = (signs[:, :-1] * signs[:, 1:] < 0).sum(axis=1).astype(np.float32)

    xc3 = xc ** 3
    xc4 = xc ** 4
    skew = xc3.mean(axis=1) / (std ** 3)
    kurt = xc4.mean(axis=1) / (std ** 4) - 3.0

    feats = np.column_stack([
        mean, std, minv, maxv, rangev,
        mean_abs_diff1, max_abs_diff1, mean_abs_diff2,
        sum_sq_diff1, sum_sq_diff2,
        autocorr1, zc, skew, kurt
    ]).astype(np.float32)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64

    X = extract_features(X_bytes)
    n, F = X.shape
    assert F == 14

    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0) + 1e-8
    Z = (X - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)

    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    params = [W, b]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x54534654, F, C, 0)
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

static void compute_features(const unsigned char *x, float *feats) {
    float sum = 0.0f, sum_sq = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum_sq += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float variance = sum_sq / 64.0f - mean * mean;
    if (variance < 0) variance = 0;
    float std = sqrtf(variance) + 1e-8f;
    float range = maxv - minv;

    float mean_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f, sum_sq_diff1 = 0.0f;
    float prev = (float)x[0];
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i];
        float diff = cur - prev;
        float abs_diff = diff >= 0 ? diff : -diff;
        mean_abs_diff1 += abs_diff;
        if (abs_diff > max_abs_diff1) max_abs_diff1 = abs_diff;
        sum_sq_diff1 += diff * diff;
        prev = cur;
    }
    mean_abs_diff1 /= 63.0f;

    float mean_abs_diff2 = 0.0f, sum_sq_diff2 = 0.0f;
    float prev2 = (float)x[0];
    float prev1 = (float)x[1];
    for (int i = 2; i < 64; i++) {
        float cur = (float)x[i];
        float diff2 = cur - 2.0f * prev1 + prev2;
        float abs_diff2 = diff2 >= 0 ? diff2 : -diff2;
        mean_abs_diff2 += abs_diff2;
        sum_sq_diff2 += diff2 * diff2;
        prev2 = prev1;
        prev1 = cur;
    }
    mean_abs_diff2 /= 62.0f;

    float xc[64];
    float sum_xc_sq = 0.0f;
    for (int i = 0; i < 64; i++) {
        xc[i] = (float)x[i] - mean;
        sum_xc_sq += xc[i] * xc[i];
    }
    float autocorr_num = 0.0f;
    for (int i = 0; i < 63; i++) autocorr_num += xc[i] * xc[i + 1];
    float autocorr1 = autocorr_num / (sum_xc_sq + 1e-8f);

    int zc = 0;
    float prev_sign = xc[0] >= 0 ? 1.0f : -1.0f;
    for (int i = 1; i < 64; i++) {
        float cur_sign = xc[i] >= 0 ? 1.0f : -1.0f;
        if (prev_sign * cur_sign < 0) zc++;
        prev_sign = cur_sign;
    }

    float sum_xc3 = 0.0f, sum_xc4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = xc[i];
        float v2 = v * v;
        sum_xc3 += v2 * v;
        sum_xc4 += v2 * v2;
    }
    float skew = sum_xc3 / 64.0f / (std * std * std);
    float kurt = sum_xc4 / 64.0f / (std * std * std * std) - 3.0f;

    int idx = 0;
    feats[idx++] = mean;
    feats[idx++] = std;
    feats[idx++] = minv;
    feats[idx++] = maxv;
    feats[idx++] = range;
    feats[idx++] = mean_abs_diff1;
    feats[idx++] = max_abs_diff1;
    feats[idx++] = mean_abs_diff2;
    feats[idx++] = sum_sq_diff1;
    feats[idx++] = sum_sq_diff2;
    feats[idx++] = autocorr1;
    feats[idx++] = (float)zc;
    feats[idx++] = skew;
    feats[idx++] = kurt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2], H = hd[3];
    if (C != 2 || H != 0 || F != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[14], standardized[14], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feats);
        for (int j = 0; j < F; j++) standardized[j] = (feats[j] - feat_mean[j]) / feat_std[j];

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += standardized[j] * W[(long)j * C + c];
            scores[c] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```