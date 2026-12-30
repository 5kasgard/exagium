```hypothesis
Family: label-stat (statistical feature extraction + logistic regression). Computes 16 time-series features (mean, variance, autocorrelations, difference statistics, etc.) from each 64-byte window, standardizes them, and trains a linear classifier. This captures the temporal structure of sinusoidal anomalies (spikes, level shifts, frequency changes) more sample-efficiently than raw bytes, and reduces inference cost (16 features vs 64 bytes). Failure: dev accuracy ≤ label-linear or instructions/item not lower.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
N_FEATURES = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n = X.shape[0]
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)
    for i in range(n):
        x = X[i].astype(np.float32)
        mean = x.mean()
        var = x.var()
        maxv = x.max()
        minv = x.min()
        rangev = maxv - minv
        diff = x[1:] - x[:-1]
        mean_diff = diff.mean()
        var_diff = diff.var()
        max_diff = diff.max()
        min_diff = diff.min()
        if var > 0:
            ac1 = np.sum((x[:-1]-mean)*(x[1:]-mean)) / (63*var)
            ac2 = np.sum((x[:-2]-mean)*(x[2:]-mean)) / (62*var)
        else:
            ac1 = 0.0
            ac2 = 0.0
        centered = x - mean
        zc = np.sum((centered[:-1]*centered[1:]) < 0) / 63.0
        diff2 = x[2:] - 2*x[1:-1] + x[:-2]
        hf_energy = np.mean(diff2**2)
        mean_abs_diff = np.mean(np.abs(diff))
        max_abs_diff = np.max(np.abs(diff))
        energy = np.mean(x**2)
        feats[i] = [mean, var, maxv, minv, rangev, mean_diff, var_diff, max_diff, min_diff,
                    ac1, ac2, zc, hf_energy, mean_abs_diff, max_abs_diff, energy]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_features(X)
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-8
    F_std = (F - f_mean) / f_std
    n, k = F_std.shape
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
            z, yy = F_std[idx], y[idx]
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
    out = struct.pack("<3I", MAGIC, N_FEATURES, C)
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

#define N_FEATURES 16
#define WINDOW_SIZE 64

static void compute_features(const unsigned char *input, float *feat) {
    float x[WINDOW_SIZE];
    for (int i = 0; i < WINDOW_SIZE; i++) x[i] = (float)input[i];

    float sum = 0.0f, maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
        sum += x[i];
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    float mean = sum / WINDOW_SIZE;
    float range = maxv - minv;

    float var_sum = 0.0f;
    float diff_sum = 0.0f, diff_sq_sum = 0.0f;
    float diff_max = -1e9f, diff_min = 1e9f;
    float abs_diff_sum = 0.0f, abs_diff_max = 0.0f;
    float ac1_num = 0.0f, ac2_num = 0.0f;
    int zc_count = 0;
    float hf_energy_sum = 0.0f;
    float energy_sum = 0.0f;

    for (int i = 0; i < WINDOW_SIZE; i++) {
        float xc = x[i] - mean;
        var_sum += xc * xc;
        energy_sum += x[i] * x[i];
        if (i > 0) {
            float d = x[i] - x[i-1];
            diff_sum += d;
            diff_sq_sum += d * d;
            if (d > diff_max) diff_max = d;
            if (d < diff_min) diff_min = d;
            float ad = fabsf(d);
            abs_diff_sum += ad;
            if (ad > abs_diff_max) abs_diff_max = ad;
            ac1_num += (x[i-1] - mean) * xc;
            if ((x[i-1] - mean) * xc < 0.0f) zc_count++;
        }
        if (i > 1) {
            ac2_num += (x[i-2] - mean) * xc;
            float d2 = x[i] - 2.0f*x[i-1] + x[i-2];
            hf_energy_sum += d2 * d2;
        }
    }
    float var = var_sum / WINDOW_SIZE;
    float mean_diff = diff_sum / 63.0f;
    float diff_var = (diff_sq_sum - 63.0f * mean_diff * mean_diff) / 63.0f;
    if (diff_var < 0.0f) diff_var = 0.0f;
    float ac1 = (var > 0.0f) ? (ac1_num / (63.0f * var)) : 0.0f;
    float ac2 = (var > 0.0f) ? (ac2_num / (62.0f * var)) : 0.0f;
    float zc = (float)zc_count / 63.0f;
    float hf_energy = hf_energy_sum / 62.0f;
    float mean_abs_diff = abs_diff_sum / 63.0f;
    float energy = energy_sum / WINDOW_SIZE;

    feat[0] = mean;
    feat[1] = var;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = range;
    feat[5] = mean_diff;
    feat[6] = diff_var;
    feat[7] = diff_max;
    feat[8] = diff_min;
    feat[9] = ac1;
    feat[10] = ac2;
    feat[11] = zc;
    feat[12] = hf_energy;
    feat[13] = mean_abs_diff;
    feat[14] = abs_diff_max;
    feat[15] = energy;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hdr[1];
    int n_classes = hdr[2];
    if (n_features != N_FEATURES || n_classes != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12L + (long)n_features * 4 * 2 + (long)n_features * n_classes * 4 + (long)n_classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *f_mean = (float *)(wb + 12);
    float *f_std = f_mean + n_features;
    float *W = f_std + n_features;
    float *b = W + (long)n_features * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEATURES];
    float std_feat[N_FEATURES];
    float scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != WINDOW_SIZE) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WINDOW_SIZE); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < n_features; j++) {
            std_feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        for (int c = 0; c < n_classes; c++) {
            scores[c] = b[c];
            for (int j = 0; j < n_features; j++) {
                scores[c] += std_feat[j] * W[(long)j * n_classes + c];
            }
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```