```hypothesis
Family: label-statlog (statistical features + logistic regression).
Why: Anomalies (spike, level shift, frequency change) in 64-sample sinusoids are better captured by a few handcrafted statistics (mean, std, range, zero-crossings, lag-1 autocorrelation, mean absolute difference) than by raw per-byte linear weights. A linear model on 6 normalized features is extremely fast at inference (O(64) feature extraction + 6*2 multiply-adds) and should outperform label-linear on this low-rate anomaly task.
Failure signal: If dev accuracy does not exceed label-linear (or matches it but with higher CPU cost), the feature set is insufficient for this anomaly type.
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


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)  # 0-255
    feats = np.zeros((n, 6), dtype=np.float32)
    for i in range(n):
        x = X[i]
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.max() - x.min()
        xc = x - x.mean()
        zero_cross = np.sum((xc[:-1] * xc[1:]) < 0)
        feats[i, 3] = zero_cross
        if x.std() > 0:
            acf1 = np.corrcoef(x[:-1], x[1:])[0, 1]
        else:
            acf1 = 0.0
        feats[i, 4] = acf1
        feats[i, 5] = np.mean(np.abs(np.diff(x)))
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    Z = extract_features(X_bytes)
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std
    n, k = Z.shape  # k=6
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    magic = 0x53544C47  # "STLG"
    out = struct.pack("<4i", magic, k, C, 0)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = var > 0.0f ? sqrtf(var) : 0.0f;
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv - minv;

    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        float a = (float)x[i] - mean;
        float b = (float)x[i+1] - mean;
        if (a * b < 0.0f) zero_cross++;
    }
    feat[3] = (float)zero_cross;

    float acf1 = 0.0f;
    if (std > 0.0f) {
        float cov = 0.0f;
        for (int i = 0; i < 63; i++) {
            cov += ((float)x[i] - mean) * ((float)x[i+1] - mean);
        }
        cov /= 63.0f;
        acf1 = cov / (std * std);
    }
    feat[4] = acf1;

    float mad = 0.0f;
    for (int i = 0; i < 63; i++) {
        mad += fabsf((float)x[i+1] - (float)x[i]);
    }
    feat[5] = mad / 63.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544C47) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (k != 6 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * k * 2 + 4L * k * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + k;
    const float *W1 = std + k;
    const float *b1 = W1 + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[6], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < k; j++) {
            feat[j] = (feat[j] - mean[j]) / std[j];
        }
        for (int c = 0; c < C; c++) {
            scores[c] = b1[c];
            for (int j = 0; j < k; j++) {
                scores[c] += feat[j] * W1[(long)j * C + c];
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```