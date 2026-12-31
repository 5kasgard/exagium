```hypothesis
We propose a feature-based linear model (anomfeat-linear) that computes 9 handcrafted time-series features (mean, std, max, min, max absolute first/second differences, zero-crossings, autocorrelation at lags 1 and 2) from each 64-sample window, standardizes them, and applies logistic regression. This captures the temporal structure of anomalies (spikes, level shifts, frequency changes) more effectively than per-position linear models, while remaining extremely fast at inference (a few hundred FLOPs per item). If dev accuracy does not exceed 0.988 or inference cost exceeds 50k instructions, the approach fails.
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


def compute_features(X):  # X is (N, 64) uint8
    N = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((N, 9), dtype=np.float32)
    for i in range(N):
        x = Xf[i]
        mean = x.mean()
        std = x.std()
        feats[i, 0] = mean
        feats[i, 1] = std
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        diff1 = np.abs(np.diff(x))
        feats[i, 4] = diff1.max() if len(diff1) > 0 else 0.0
        diff2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
        feats[i, 5] = diff2.max() if len(diff2) > 0 else 0.0
        centered = x - mean
        signs = np.sign(centered)
        nz = signs != 0
        if nz.any():
            nz_signs = signs[nz]
            zc = np.sum(nz_signs[1:] * nz_signs[:-1] < 0)
        else:
            zc = 0
        feats[i, 6] = float(zc)
        if std > 0:
            ac1 = np.sum(centered[:-1] * centered[1:]) / np.sum(centered**2)
            ac2 = np.sum(centered[:-2] * centered[2:]) / np.sum(centered**2)
        else:
            ac1 = 0.0
            ac2 = 0.0
        feats[i, 7] = ac1
        feats[i, 8] = ac2
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_features(X)
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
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
            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<3i", 0x414E4F4D, k, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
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
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    float var = 0.0f;
    float maxv = x[0], minv = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    float std = sqrtf(var / 64.0f);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;

    float max_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(x[i+1] - x[i]);
        if (d > max_diff1) max_diff1 = d;
    }
    feat[4] = max_diff1;

    float max_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf(x[i+2] - 2.0f * x[i+1] + x[i]);
        if (d > max_diff2) max_diff2 = d;
    }
    feat[5] = max_diff2;

    int zc = 0;
    int last_sign = 0;
    for (int i = 0; i < 64; i++) {
        float c = x[i] - mean;
        int s = (c > 0) ? 1 : (c < 0 ? -1 : 0);
        if (s != 0) {
            if (last_sign != 0 && s != last_sign) zc++;
            last_sign = s;
        }
    }
    feat[6] = (float)zc;

    if (std > 0.0f) {
        float num1 = 0.0f, num2 = 0.0f, den = 0.0f;
        for (int i = 0; i < 64; i++) {
            float c = x[i] - mean;
            den += c * c;
        }
        for (int i = 0; i < 63; i++) {
            float c1 = x[i] - mean;
            float c2 = x[i+1] - mean;
            num1 += c1 * c2;
        }
        for (int i = 0; i < 62; i++) {
            float c1 = x[i] - mean;
            float c2 = x[i+2] - mean;
            num2 += c1 * c2;
        }
        feat[7] = num1 / den;
        feat[8] = num2 / den;
    } else {
        feat[7] = 0.0f;
        feat[8] = 0.0f;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (k != 9 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * k + 4L * k + 4L * k * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + k;
    const float *W = f_std + k;
    const float *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[9], z[9], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < k; j++) z[j] = (feat[j] - f_mean[j]) / f_std[j];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < k; j++) s += z[j] * W[(long)j * C + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```