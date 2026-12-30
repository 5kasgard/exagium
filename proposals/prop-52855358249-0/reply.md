```hypothesis
Family: statmlp (statistical features + small MLP). The anomaly windows are 64-sample quantized sinusoids with three anomaly types: spike (local), level shift (global offset), frequency change (structural). Handcrafted temporal features (mean, std, diffs, autocorr, half-window shifts, outlier counts, skew/kurtosis) capture these efficiently. A 2-layer MLP (H=16) on 20 features should exceed label-linear (0.9695) and featlog (0.9795) at lower cost than CNN/ResNet. Failure: accuracy ≤ 0.975 or instructions > 10k/item.
```
```python
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544D4C  # "STML"
NFEAT = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    n, d = X.shape
    assert d == 64
    feats = np.zeros((n, NFEAT), np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        mean = xi.mean()
        std = xi.std() + 1e-6
        min_v = xi.min()
        max_v = xi.max()
        range_v = max_v - min_v
        mean_abs_dev = np.abs(xi - mean).mean()
        max_abs_dev = np.abs(xi - mean).max()

        diff1 = xi[1:] - xi[:-1]
        mean_abs_diff1 = np.abs(diff1).mean()
        max_abs_diff1 = np.abs(diff1).max()
        std_diff1 = diff1.std() + 1e-6
        zero_cross_diff1 = ((diff1[:-1] * diff1[1:]) < 0).sum() / 62.0

        diff2 = diff1[1:] - diff1[:-1]
        mean_abs_diff2 = np.abs(diff2).mean()
        max_abs_diff2 = np.abs(diff2).max()

        half = 32
        mean_first = xi[:half].mean()
        mean_second = xi[half:].mean()
        level_shift = mean_first - mean_second
        std_first = xi[:half].std()
        std_second = xi[half:].std()
        scale_shift = std_first - std_second

        xc = xi - mean
        autocorr = (xc[:-1] * xc[1:]).sum() / (xc * xc).sum()

        upper_thresh = mean + 2 * std
        lower_thresh = mean - 2 * std
        outlier_upper = (xi > upper_thresh).sum() / 64.0
        outlier_lower = (xi < lower_thresh).sum() / 64.0

        z = (xi - mean) / std
        skew = (z ** 3).mean()
        kurt = (z ** 4).mean() - 3.0

        feats[i] = [mean, std, min_v, max_v, range_v, mean_abs_dev, max_abs_dev,
                    mean_abs_diff1, max_abs_diff1, std_diff1, zero_cross_diff1,
                    mean_abs_diff2, max_abs_diff2, level_shift, scale_shift,
                    autocorr, outlier_upper, outlier_lower, skew, kurt]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)
    fmean = F.mean(axis=0)
    fstd = F.std(axis=0) + 1e-6
    Z = ((F - fmean) / fstd).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, NFEAT, H, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (nfeat != 20 || C != 2 || H != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * nfeat + (long)nfeat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 4);
    const float *fstd = fmean + nfeat;
    const float *W1 = fstd + nfeat;
    const float *b1 = W1 + (long)nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float sum = 0, sum2 = 0, min_v = 255, max_v = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean) + 1e-6f;
        float range_v = max_v - min_v;

        float mean_abs_dev = 0, max_abs_dev = 0;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(xi[j] - mean);
            mean_abs_dev += d;
            if (d > max_abs_dev) max_abs_dev = d;
        }
        mean_abs_dev /= 64.0f;

        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = xi[j+1] - xi[j];
        float mean_abs_diff1 = 0, max_abs_diff1 = 0, sum_diff1 = 0, sum2_diff1 = 0;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(diff1[j]);
            mean_abs_diff1 += d;
            if (d > max_abs_diff1) max_abs_diff1 = d;
            sum_diff1 += diff1[j];
            sum2_diff1 += diff1[j] * diff1[j];
        }
        mean_abs_diff1 /= 63.0f;
        float mean_diff1 = sum_diff1 / 63.0f;
        float std_diff1 = sqrtf(sum2_diff1 / 63.0f - mean_diff1 * mean_diff1) + 1e-6f;

        int zero_cross = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j+1] < 0) zero_cross++;
        float zero_cross_diff1 = zero_cross / 62.0f;

        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        float mean_abs_diff2 = 0, max_abs_diff2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(diff2[j]);
            mean_abs_diff2 += d;
            if (d > max_abs_diff2) max_abs_diff2 = d;
        }
        mean_abs_diff2 /= 62.0f;

        float sum_first = 0, sum2_first = 0, sum_second = 0, sum2_second = 0;
        for (int j = 0; j < 32; j++) {
            float v = xi[j];
            sum_first += v; sum2_first += v * v;
        }
        for (int j = 32; j < 64; j++) {
            float v = xi[j];
            sum_second += v; sum2_second += v * v;
        }
        float mean_first = sum_first / 32.0f;
        float mean_second = sum_second / 32.0f;
        float level_shift = mean_first - mean_second;
        float std_first = sqrtf(sum2_first / 32.0f - mean_first * mean_first);
        float std_second = sqrtf(sum2_second / 32.0f - mean_second * mean_second);
        float scale_shift = std_first - std_second;

        float xc[64], sum_xc2 = 0, sum_xc_lag = 0;
        for (int j = 0; j < 64; j++) {
            xc[j] = xi[j] - mean;
            sum_xc2 += xc[j] * xc[j];
        }
        for (int j = 0; j < 63; j++) sum_xc_lag += xc[j] * xc[j+1];
        float autocorr = sum_xc_lag / (sum_xc2 + 1e-6f);

        float upper_thresh = mean + 2 * std;
        float lower_thresh = mean - 2 * std;
        int out_upper = 0, out_lower = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] > upper_thresh) out_upper++;
            if (xi[j] < lower_thresh) out_lower++;
        }
        float outlier_upper = out_upper / 64.0f;
        float outlier_lower = out_lower / 64.0f;

        float sum_z3 = 0, sum_z4 = 0;
        for (int j = 0; j < 64; j++) {
            float z = (xi[j] - mean) / std;
            sum_z3 += z * z * z;
            sum_z4 += z * z * z * z;
        }
        float skew = sum_z3 / 64.0f;
        float kurt = sum_z4 / 64.0f - 3.0f;

        feat[0] = mean; feat[1] = std; feat[2] = min_v; feat[3] = max_v; feat[4] = range_v;
        feat[5] = mean_abs_dev; feat[6] = max_abs_dev;
        feat[7] = mean_abs_diff1; feat[8] = max_abs_diff1; feat[9] = std_diff1; feat[10] = zero_cross_diff1;
        feat[11] = mean_abs_diff2; feat[12] = max_abs_diff2;
        feat[13] = level_shift; feat[14] = scale_shift;
        feat[15] = autocorr;
        feat[16] = outlier_upper; feat[17] = outlier_lower;
        feat[18] = skew; feat[19] = kurt;

        for (int j = 0; j < nfeat; j++) feat[j] = (feat[j] - fmean[j]) / fstd[j];

        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int j = 0; j < nfeat; j++) acc += feat[j] * W1[(long)j * H + u];
            h[u] = acc > 0 ? acc : 0;
        }

        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            for (int c = 0; c < C; c++) s[c] += hu * W2[(long)u * C + c];
        }

        unsigned char best = (s[1] > s[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```