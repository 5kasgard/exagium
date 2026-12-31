```hypothesis
The anomaly task (spikes, level shifts, frequency changes in 64-sample sinusoids) is better captured by explicit statistical features than by a linear model on raw bytes. A linear classifier on 12 handcrafted features (mean, std, min, max, median, total variation, diff stats, autocorrelations) should exceed label-linear accuracy while being cheaper (12*2 multiply-adds per item). If dev accuracy does not beat label-linear by ≥0.5%, the feature set is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FEATURES = 12
MAGIC = 0x53544154  # "STAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x_bytes):
    """x_bytes: 1D uint8 array of length 64. Returns float32 array of 12 features."""
    x = x_bytes.astype(np.float32)
    n = len(x)
    # 1 mean
    mean = x.mean()
    # 2 std
    std = x.std()
    # 3 max
    mx = x.max()
    # 4 min
    mn = x.min()
    # 5 median
    sorted_x = np.sort(x)
    median = (sorted_x[n//2 - 1] + sorted_x[n//2]) * 0.5
    # 6 total variation
    diff = np.abs(np.diff(x))
    tv = diff.sum()
    # 7 mean diff
    mean_diff = np.diff(x).mean()
    # 8 std diff
    std_diff = np.diff(x).std()
    # 9 max diff
    max_diff = np.diff(x).max()
    # 10 min diff
    min_diff = np.diff(x).min()
    # 11 autocorr lag 1
    x1 = x[:-1]; x2 = x[1:]
    std1 = x1.std(); std2 = x2.std()
    if std1 > 1e-8 and std2 > 1e-8:
        ac1 = np.corrcoef(x1, x2)[0,1]
    else:
        ac1 = 0.0
    # 12 autocorr lag 2
    x1 = x[:-2]; x2 = x[2:]
    std1 = x1.std(); std2 = x2.std()
    if std1 > 1e-8 and std2 > 1e-8:
        ac2 = np.corrcoef(x1, x2)[0,1]
    else:
        ac2 = 0.0
    feats = np.array([mean, std, mx, mn, median, tv, mean_diff, std_diff, max_diff, min_diff, ac1, ac2], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # Compute features for all training samples
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    for i in range(n):
        feats[i] = compute_features(X_bytes[i])
    # Normalize features using training statistics
    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std[f_std < 1e-8] = 1.0
    Z = (feats - f_mean) / f_std
    # Linear model (logistic regression) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NUM_FEATURES, C)) * math.sqrt(6.0 / NUM_FEATURES)).astype(np.float32)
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
            # softmax gradient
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
    # Write weights file
    # magic, num_features, num_classes, f_mean[12], f_std[12], W[12*2], b[2]
    out = struct.pack("<3i", MAGIC, NUM_FEATURES, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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

static int cmp_uchar(const void *a, const void *b) {
    return (*(const unsigned char*)a) - (*(const unsigned char*)b);
}

static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float mx = 0.0f, mn = 255.0f;
    unsigned char sorted[64];
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sorted[i] = x[i];
        if (v > mx) mx = v;
        if (v < mn) mn = v;
    }
    float mean = sum / 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = (float)x[i] - mean;
        sum2 += d * d;
    }
    float std = sqrtf(sum2 / 64.0f);
    qsort(sorted, 64, 1, cmp_uchar);
    float median = (sorted[31] + sorted[32]) * 0.5f;

    float tv = 0.0f, sum_diff = 0.0f, sum_diff2 = 0.0f;
    float max_diff = -1e9f, min_diff = 1e9f;
    float diff[63];
    for (int i = 1; i < 64; i++) {
        float d = (float)x[i] - (float)x[i-1];
        diff[i-1] = d;
        tv += fabsf(d);
        sum_diff += d;
        if (d > max_diff) max_diff = d;
        if (d < min_diff) min_diff = d;
    }
    float mean_diff = sum_diff / 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff[i] - mean_diff;
        sum_diff2 += d * d;
    }
    float std_diff = sqrtf(sum_diff2 / 63.0f);

    // autocorr lag 1
    float ac1 = 0.0f;
    float mean1 = 0.0f, mean2 = 0.0f, std1 = 0.0f, std2 = 0.0f, cov = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean1 += (float)x[i];
        mean2 += (float)x[i+1];
    }
    mean1 /= 63.0f; mean2 /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d1 = (float)x[i] - mean1;
        float d2 = (float)x[i+1] - mean2;
        std1 += d1 * d1;
        std2 += d2 * d2;
        cov += d1 * d2;
    }
    if (std1 > 1e-8f && std2 > 1e-8f) {
        ac1 = cov / (sqrtf(std1) * sqrtf(std2));
    }

    // autocorr lag 2
    float ac2 = 0.0f;
    mean1 = 0.0f; mean2 = 0.0f; std1 = 0.0f; std2 = 0.0f; cov = 0.0f;
    for (int i = 0; i < 62; i++) {
        mean1 += (float)x[i];
        mean2 += (float)x[i+2];
    }
    mean1 /= 62.0f; mean2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d1 = (float)x[i] - mean1;
        float d2 = (float)x[i+2] - mean2;
        std1 += d1 * d1;
        std2 += d2 * d2;
        cov += d1 * d2;
    }
    if (std1 > 1e-8f && std2 > 1e-8f) {
        ac2 = cov / (sqrtf(std1) * sqrtf(std2));
    }

    feat[0] = mean;
    feat[1] = std;
    feat[2] = mx;
    feat[3] = mn;
    feat[4] = median;
    feat[5] = tv;
    feat[6] = mean_diff;
    feat[7] = std_diff;
    feat[8] = max_diff;
    feat[9] = min_diff;
    feat[10] = ac1;
    feat[11] = ac2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_features = hd[1], C = hd[2];
    if (num_features != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (num_features * 2 + num_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *f_mean = (float *)(hd + 3);
    float *f_std = f_mean + num_features;
    float *W = f_std + num_features;
    float *b = W + num_features * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], norm_feat[12], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 12; j++) {
            norm_feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < 12; j++) {
                s += norm_feat[j] * W[j * C + c];
            }
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```