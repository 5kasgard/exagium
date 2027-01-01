```hypothesis
Family label-stat: handcrafted statistical features (mean, std, differences, autocorrelations) capture anomaly types (spike, level shift, frequency change) better than raw bytes. A linear classifier on 16 normalized features should exceed label-linear accuracy with similar or lower CPU cost (only 16 features vs 64 bytes). Failure: if dev accuracy <= label-linear or CPU cost higher.
```

```python
import json, math, struct, sys
import numpy as np

F = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(window):
    x = np.frombuffer(window, dtype=np.uint8).astype(np.float64)
    mean = x.mean()
    std = x.std()
    maxv = x.max()
    minv = x.min()
    rangev = maxv - minv
    diff1 = x[1:] - x[:-1]
    mean_abs_diff1 = np.abs(diff1).mean()
    std_diff1 = diff1.std()
    max_abs_diff1 = np.abs(diff1).max()
    spike_thresh = mean + 3 * std
    spike_count = np.sum(x > spike_thresh)
    x_norm = x - mean
    var = np.dot(x_norm, x_norm)
    acf = []
    for lag in [1,2,3,4]:
        if lag < len(x):
            acf.append(np.dot(x_norm[:-lag], x_norm[lag:]) / var if var > 0 else 0.0)
        else:
            acf.append(0.0)
    acf1, acf2, acf3, acf4 = acf
    diff2 = diff1[1:] - diff1[:-1]
    mean_diff2 = diff2.mean()
    std_diff2 = diff2.std()
    max_abs_diff2 = np.abs(diff2).max()
    return [mean, std, maxv, minv, rangev, mean_abs_diff1, std_diff1, max_abs_diff1,
            spike_count, acf1, acf2, acf3, acf4, mean_diff2, std_diff2, max_abs_diff2]

def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X = np.array([compute_features(rec) for rec in train_in], dtype=np.float64)
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    C = card["classes"]
    n, f = X.shape
    assert f == F
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std
    Z = Z.astype(np.float32)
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
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53544154, F, 0, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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

void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean * mean));
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;
    float diff1[63];
    float sum_abs_diff1 = 0.0f, sum_diff1 = 0.0f, sum_diff1_sq = 0.0f;
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = (float)x[i+1] - (float)x[i];
        diff1[i] = d;
        float ad = fabsf(d);
        sum_abs_diff1 += ad;
        sum_diff1 += d;
        sum_diff1_sq += d * d;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    float mean_abs_diff1 = sum_abs_diff1 / 63.0f;
    float mean_diff1 = sum_diff1 / 63.0f;
    float std_diff1 = sqrtf(fmaxf(0.0f, sum_diff1_sq / 63.0f - mean_diff1 * mean_diff1));
    feat[5] = mean_abs_diff1;
    feat[6] = std_diff1;
    feat[7] = max_abs_diff1;
    float spike_thresh = mean + 3.0f * std;
    int spike_count = 0;
    for (int i = 0; i < 64; i++) {
        if ((float)x[i] > spike_thresh) spike_count++;
    }
    feat[8] = (float)spike_count;
    float x_norm[64];
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        x_norm[i] = (float)x[i] - mean;
        var += x_norm[i] * x_norm[i];
    }
    float acf[4] = {0};
    for (int lag = 1; lag <= 4; lag++) {
        float cov = 0.0f;
        for (int i = 0; i < 64 - lag; i++) {
            cov += x_norm[i] * x_norm[i + lag];
        }
        acf[lag-1] = (var > 0.0f) ? cov / var : 0.0f;
    }
    feat[9] = acf[0];
    feat[10] = acf[1];
    feat[11] = acf[2];
    feat[12] = acf[3];
    float diff2[62];
    float sum_diff2 = 0.0f, sum_diff2_sq = 0.0f;
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff1[i+1] - diff1[i];
        diff2[i] = d;
        sum_diff2 += d;
        sum_diff2_sq += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    float mean_diff2 = sum_diff2 / 62.0f;
    float std_diff2 = sqrtf(fmaxf(0.0f, sum_diff2_sq / 62.0f - mean_diff2 * mean_diff2));
    feat[13] = mean_diff2;
    feat[14] = std_diff2;
    feat[15] = max_abs_diff2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float norm_feat[16];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) {
            norm_feat[j] = (feat[j] - mean[j]) / std[j];
        }
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) {
                s += norm_feat[j] * W[j * C + c];
            }
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```