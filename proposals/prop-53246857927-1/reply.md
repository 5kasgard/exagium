```hypothesis
Family "featlin": 16 handcrafted time-domain features (mean, std, min, max, range, first-last diff, total variation, max abs deviation, zero crossings, autocorrelation lags 1-4, peak/valley counts, energy) fed to a logistic regression. These features directly target the three anomaly types: spikes (max deviation, total variation), level shifts (first-last diff, mean), frequency changes (autocorrelation, zero crossings). The model is tiny (16*2 weights) and inference is a few hundred FLOPs. If dev accuracy does not exceed 0.97, the feature set lacks frequency resolution and needs FFT bins.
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


def dequantize(bytes_arr):
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(X):
    n = X.shape[0]
    feats = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        x = X[i]
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = feats[i, 3] - feats[i, 2]
        feats[i, 5] = x[0] - x[-1]
        diff = np.diff(x)
        feats[i, 6] = np.abs(diff).sum()
        feats[i, 7] = np.abs(x - feats[i, 0]).max()
        xc = x - feats[i, 0]
        feats[i, 8] = ((xc[:-1] * xc[1:]) < 0).sum()
        for lag in range(1, 5):
            if lag < 64:
                corr = np.corrcoef(x[:-lag], x[lag:])[0, 1]
                feats[i, 8 + lag] = 0.0 if np.isnan(corr) else corr
            else:
                feats[i, 8 + lag] = 0.0
        peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
        valleys = ((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:])).sum()
        feats[i, 13] = peaks
        feats[i, 14] = valleys
        feats[i, 15] = (x**2).sum()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = dequantize(X_bytes)
    F = 16
    features = compute_features(X)
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    features_n = (features - feat_mean) / feat_std
    n, k = features_n.shape
    assert k == F
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = features_n[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x46454154, F, C)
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

void compute_features(const float *x, float *feats) {
    float sum = 0.0f, sum_sq = 0.0f;
    float min = x[0], max = x[0];
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        sum += v;
        sum_sq += v * v;
        if (v < min) min = v;
        if (v > max) max = v;
    }
    float mean = sum / 64.0f;
    float variance = sum_sq / 64.0f - mean * mean;
    float std = variance > 0.0f ? sqrtf(variance) : 0.0f;
    feats[0] = mean;
    feats[1] = std;
    feats[2] = min;
    feats[3] = max;
    feats[4] = max - min;
    feats[5] = x[0] - x[63];
    float tv = 0.0f, max_dev = 0.0f;
    for (int i = 0; i < 63; i++) tv += fabsf(x[i+1] - x[i]);
    for (int i = 0; i < 64; i++) {
        float dev = fabsf(x[i] - mean);
        if (dev > max_dev) max_dev = dev;
    }
    feats[6] = tv;
    feats[7] = max_dev;
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        float a = x[i] - mean, b = x[i+1] - mean;
        if (a * b < 0.0f) zero_cross++;
    }
    feats[8] = (float)zero_cross;
    for (int lag = 1; lag <= 4; lag++) {
        float corr = 0.0f;
        if (lag < 64) {
            float sum_xy = 0.0f, sum_x = 0.0f, sum_y = 0.0f, sum_x2 = 0.0f, sum_y2 = 0.0f;
            int n = 64 - lag;
            for (int i = 0; i < n; i++) {
                float xi = x[i], yi = x[i+lag];
                sum_xy += xi * yi;
                sum_x += xi;
                sum_y += yi;
                sum_x2 += xi * xi;
                sum_y2 += yi * yi;
            }
            float num = n * sum_xy - sum_x * sum_y;
            float den_x = n * sum_x2 - sum_x * sum_x;
            float den_y = n * sum_y2 - sum_y * sum_y;
            if (den_x > 0.0f && den_y > 0.0f) corr = num / sqrtf(den_x * den_y);
        }
        feats[8+lag] = corr;
    }
    int peaks = 0, valleys = 0;
    for (int i = 1; i < 63; i++) {
        if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;
        if (x[i] < x[i-1] && x[i] < x[i+1]) valleys++;
    }
    feats[13] = (float)peaks;
    feats[14] = (float)valleys;
    feats[15] = sum_sq;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 16) { fprintf(stderr, "unexpected F or C\n"); return 3; }
    long expected = 12 + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(wbuf + 12);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float samples[64], feats[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) samples[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        compute_features(samples, feats);
        for (int f = 0; f < F; f++) feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) sum += feats[f] * W[f * C + c];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```