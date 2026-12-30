```hypothesis
Handcrafted temporal features (mean, std, differences, extremes, spike counts) capture the three anomaly types (spike, level shift, frequency change) better than per-byte linear model, with far fewer parameters and lower inference cost. If dev accuracy does not exceed label-linear (0.9695), the feature set is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 10
MAGIC = 0x48464C41  # "AFLA" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(window_bytes):
    arr = np.frombuffer(window_bytes, dtype=np.uint8).astype(np.float32)
    mu = arr.mean()
    sigma = arr.std()
    diff1 = np.diff(arr)
    abs_diff1 = np.abs(diff1)
    max_abs_diff1 = abs_diff1.max()
    mean_abs_diff1 = abs_diff1.mean()
    diff2 = np.diff(arr, n=2)
    abs_diff2 = np.abs(diff2)
    max_abs_diff2 = abs_diff2.max()
    mean_abs_diff2 = abs_diff2.mean()
    max_val = arr.max()
    min_val = arr.min()
    spike_high = np.sum(arr > mu + 3 * sigma)
    spike_low = np.sum(arr < mu - 3 * sigma)
    return np.array([mu, sigma, max_abs_diff1, mean_abs_diff1,
                     max_abs_diff2, mean_abs_diff2,
                     max_val, min_val, spike_high, spike_low], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X_raw = np.array([extract_features(r) for r in train_recs], dtype=np.float32)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]

    rng = np.random.default_rng(SEED)
    feat_mean = X_raw.mean(axis=0)
    feat_std = X_raw.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((X_raw - feat_mean) / feat_std).astype(np.float32)

    k = N_FEAT
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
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
            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, N_FEAT, C, 0)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x48464C41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (nw < 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t n_feat = *(int32_t*)(wb + 4);
    int32_t n_class = *(int32_t*)(wb + 8);
    if (n_feat != 10 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)n_feat * 2 * 4 + (long)n_feat * n_class * 4 + (long)n_class * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float*)(wb + 16);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float sum = 0.0f, sum2 = 0.0f;
        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        float max_abs_diff2 = 0.0f, sum_abs_diff2 = 0.0f;
        float max_val = -1e9f, min_val = 1e9f;
        float prev1 = xi[0], prev2 = xi[0];
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v > max_val) max_val = v;
            if (v < min_val) min_val = v;
            if (j > 0) {
                float d1 = v - prev1;
                float ad1 = fabsf(d1);
                sum_abs_diff1 += ad1;
                if (ad1 > max_abs_diff1) max_abs_diff1 = ad1;
            }
            if (j > 1) {
                float d2 = v - 2 * prev1 + prev2;
                float ad2 = fabsf(d2);
                sum_abs_diff2 += ad2;
                if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
            }
            prev2 = prev1; prev1 = v;
        }
        float mu = sum / 64.0f;
        float sigma = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mu * mu));
        int spike_high = 0, spike_low = 0;
        float thresh_high = mu + 3 * sigma, thresh_low = mu - 3 * sigma;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            if (v > thresh_high) spike_high++;
            if (v < thresh_low) spike_low++;
        }

        feat[0] = (mu - feat_mean[0]) / feat_std[0];
        feat[1] = (sigma - feat_mean[1]) / feat_std[1];
        feat[2] = (max_abs_diff1 - feat_mean[2]) / feat_std[2];
        feat[3] = (sum_abs_diff1 / 63.0f - feat_mean[3]) / feat_std[3];
        feat[4] = (max_abs_diff2 - feat_mean[4]) / feat_std[4];
        feat[5] = (sum_abs_diff2 / 62.0f - feat_mean[5]) / feat_std[5];
        feat[6] = (max_val - feat_mean[6]) / feat_std[6];
        feat[7] = (min_val - feat_mean[7]) / feat_std[7];
        feat[8] = (spike_high - feat_mean[8]) / feat_std[8];
        feat[9] = (spike_low - feat_mean[9]) / feat_std[9];

        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int f = 0; f < 10; f++) s += feat[f] * W[f * 2 + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```