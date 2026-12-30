```hypothesis
Family: statlog (statistical features + logistic regression). The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) are global phenomena. 16 handcrafted statistics (moments, autocorrelations, difference metrics) capture them well. A linear model on standardized features is tiny, deterministic, and extremely fast at inference. It should beat label-linear (0.9695) because label-linear wastes capacity on per-position one-hot encodings. If dev accuracy < 0.9695, the feature set is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = Xf[i]
        mu = x.mean()
        xc = x - mu
        std = x.std()
        feats[i, 0] = mu
        feats[i, 1] = std
        feats[i, 2] = x.max() - x.min()
        # peaks
        peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
        feats[i, 3] = peaks
        # zero crossings
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[i, 4] = zc
        # autocorrelations
        if std > 0:
            feats[i, 5] = np.corrcoef(x[:-1], x[1:])[0, 1]
            feats[i, 6] = np.corrcoef(x[:-2], x[2:])[0, 1]
            feats[i, 7] = np.corrcoef(x[:-4], x[4:])[0, 1]
        else:
            feats[i, 5] = feats[i, 6] = feats[i, 7] = 0.0
        diff1 = x[1:] - x[:-1]
        diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
        feats[i, 8] = (diff1 ** 2).sum()          # sum sq 1st diff
        feats[i, 9] = (diff2 ** 2).sum()          # sum sq 2nd diff
        feats[i, 10] = np.abs(diff1).max()        # max |1st diff|
        feats[i, 11] = np.abs(diff2).max()        # max |2nd diff|
        feats[i, 12] = diff1.mean()               # mean 1st diff
        feats[i, 13] = diff1.var()                # var 1st diff
        feats[i, 14] = zc / 63.0                  # zero-cross rate
        total_energy = (xc ** 2).sum()
        feats[i, 15] = feats[i, 8] / total_energy if total_energy > 0 else 0.0  # HF energy ratio
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    feats = compute_features(X)
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0
    Z = ((feats - mean) / std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # weights.bin: magic, F, C, mean[F], std[F], W[F*C], b[C] (all float32 LE)
    out = struct.pack("<3i", 0x53544C47, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* statlog: statistical features + logistic regression for anomaly detection */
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
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
    }
    float mu = sum / 64.0f;
    float std = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mu * mu));
    feat[0] = mu;
    feat[1] = std;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    feat[2] = maxv - minv;

    /* peaks */
    int peaks = 0;
    for (int i = 1; i < 63; i++)
        if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;
    feat[3] = (float)peaks;

    /* zero crossings after removing mean */
    int zc = 0;
    float prev = (float)x[0] - mu;
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i] - mu;
        if (prev * cur < 0) zc++;
        prev = cur;
    }
    feat[4] = (float)zc;

    /* autocorrelations */
    auto acf = [&](int lag) -> float {
        if (std <= 0) return 0.0f;
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++)
            num += ((float)x[i] - mu) * ((float)x[i+lag] - mu);
        return num / ((64 - lag) * std * std);
    };
    feat[5] = acf(1);
    feat[6] = acf(2);
    feat[7] = acf(4);

    /* differences */
    float diff1[63], diff2[62];
    float sum_diff1 = 0.0f, sum_sq1 = 0.0f, max_abs1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff1[i] = (float)x[i+1] - (float)x[i];
        sum_diff1 += diff1[i];
        sum_sq1 += diff1[i] * diff1[i];
        float a = fabsf(diff1[i]);
        if (a > max_abs1) max_abs1 = a;
    }
    float sum_sq2 = 0.0f, max_abs2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        diff2[i] = (float)x[i+2] - 2.0f * (float)x[i+1] + (float)x[i];
        sum_sq2 += diff2[i] * diff2[i];
        float a = fabsf(diff2[i]);
        if (a > max_abs2) max_abs2 = a;
    }
    feat[8]  = sum_sq1;
    feat[9]  = sum_sq2;
    feat[10] = max_abs1;
    feat[11] = max_abs2;
    feat[12] = sum_diff1 / 63.0f;
    float mean_diff1 = feat[12];
    float var_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - mean_diff1;
        var_diff1 += d * d;
    }
    feat[13] = var_diff1 / 63.0f;
    feat[14] = (float)zc / 63.0f;

    /* HF energy ratio */
    float total_energy = sum2 - 64.0f * mu * mu;
    feat[15] = (total_energy > 0) ? (sum_sq1 / total_energy) : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544C47) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 3);
    float *std  = mean + F;
    float *W    = std + F;
    float *b    = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) z[j] = (feat[j] - mean[j]) / std[j];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) s += z[j] * W[(long)j * C + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```