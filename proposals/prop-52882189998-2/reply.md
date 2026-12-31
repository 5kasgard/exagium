```hypothesis
We propose a feature-based MLP family "anomlp" that computes 19 time-domain statistical features from each 64-byte window (mean, std, max, min, max absolute deviation, zero crossings, autocorrelations at lags 1-3, first/second difference statistics, level shift, variance ratio, high-frequency energy) and feeds them into a one-hidden-layer ReLU MLP (16 hidden units) with softmax output. The features capture the three anomaly types: spikes (max deviation, high-frequency energy), level shifts (mean difference between halves, variance ratio), and frequency changes (zero crossings, autocorrelations). This model should beat label-linear because it uses domain-specific features that are more informative than raw byte one-hot encodings, while having far fewer parameters (19*16+16*2=336 weights vs 64*256=16384) leading to lower inference cost. If the model does not exceed label-linear's accuracy (0.9695) on dev, or if its inference cost exceeds 10k instructions/item, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters (tuned on last 20% of train.in)
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (64,) uint8
    xf = x.astype(np.float32)
    n = len(xf)
    mean = xf.mean()
    std = xf.std() + 1e-8
    mx = xf.max()
    mn = xf.min()
    # max absolute deviation from mean
    mad = np.abs(xf - mean).max()
    # zero crossings of (x - mean)
    centered = xf - mean
    zc = np.sum(centered[:-1] * centered[1:] < 0)
    # autocorrelations
    acf = []
    for lag in (1, 2, 3):
        if n > lag:
            num = np.sum(centered[lag:] * centered[:-lag])
            den = np.sum(centered * centered)
            acf.append(num / den if den != 0 else 0.0)
        else:
            acf.append(0.0)
    # first differences
    diff1 = xf[1:] - xf[:-1]
    diff1_mean = diff1.mean()
    diff1_std = diff1.std() + 1e-8
    diff1_max = diff1.max()
    diff1_min = diff1.min()
    # second differences
    diff2 = diff1[1:] - diff1[:-1]
    diff2_mean = diff2.mean()
    diff2_std = diff2.std() + 1e-8
    # level shift: mean first half - mean second half
    half = n // 2
    level_shift = xf[:half].mean() - xf[half:].mean()
    # variance ratio (log)
    var1 = xf[:half].var()
    var2 = xf[half:].var()
    var_ratio = np.log(var1 / (var2 + 1e-8) + 1e-8)
    # high-frequency energy: sum of squared first differences
    hf_energy = np.sum(diff1 * diff1)
    # max absolute first difference
    max_abs_diff1 = np.abs(diff1).max()

    feats = np.array([
        mean, std, mx, mn, mad, float(zc),
        acf[0], acf[1], acf[2],
        diff1_mean, diff1_std, diff1_max, diff1_min,
        diff2_mean, diff2_std,
        level_shift, var_ratio,
        hf_energy, max_abs_diff1
    ], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features for all training windows
    F = 19
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_bytes[i])

    # standardize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0) + 1e-8
    Z = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    # magic: 0x414E4F46 ("ANOF")
    # int32: F, H, C
    # float32: feat_mean[F], feat_std[F]
    # float32: W1[F*H] (or F*C if H=0), b1[H] (or C if H=0)
    # if H>0: float32: W2[H*C], b2[C]
    out = struct.pack("<4i", 0x414E4F46, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    if H:
        out += params[0].astype("<f4").tobytes()  # W1
        out += params[1].astype("<f4").tobytes()  # b1
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    else:
        out += params[0].astype("<f4").tobytes()  # W1 (F*C)
        out += params[1].astype("<f4").tobytes()  # b1 (C)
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

// compute 19 features from 64-byte window
static void compute_features(const unsigned char *x, float *feat) {
    const int n = 64;
    float sum = 0.0f, sum2 = 0.0f;
    float mx = x[0], mn = x[0];
    for (int i = 0; i < n; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v > mx) mx = v;
        if (v < mn) mn = v;
    }
    float mean = sum / n;
    float variance = sum2 / n - mean * mean;
    float std = sqrtf(variance + 1e-8f);

    // max absolute deviation from mean
    float mad = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf((float)x[i] - mean);
        if (d > mad) mad = d;
    }

    // zero crossings of centered signal
    int zc = 0;
    float prev = (float)x[0] - mean;
    for (int i = 1; i < n; i++) {
        float cur = (float)x[i] - mean;
        if (prev * cur < 0.0f) zc++;
        prev = cur;
    }

    // autocorrelations at lags 1,2,3
    float acf[3] = {0};
    float denom = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = (float)x[i] - mean;
        denom += d * d;
    }
    for (int lag = 1; lag <= 3; lag++) {
        float num = 0.0f;
        for (int i = lag; i < n; i++) {
            num += ((float)x[i] - mean) * ((float)x[i - lag] - mean);
        }
        acf[lag - 1] = (denom != 0.0f) ? num / denom : 0.0f;
    }

    // first differences
    float diff1_sum = 0.0f, diff1_sum2 = 0.0f;
    float diff1_max = -1e9f, diff1_min = 1e9f;
    float diff1_abs_max = 0.0f;
    float diff1_sq_sum = 0.0f;
    for (int i = 1; i < n; i++) {
        float d = (float)x[i] - (float)x[i - 1];
        diff1_sum += d;
        diff1_sum2 += d * d;
        if (d > diff1_max) diff1_max = d;
        if (d < diff1_min) diff1_min = d;
        float ad = fabsf(d);
        if (ad > diff1_abs_max) diff1_abs_max = ad;
        diff1_sq_sum += d * d;
    }
    float diff1_mean = diff1_sum / (n - 1);
    float diff1_var = diff1_sum2 / (n - 1) - diff1_mean * diff1_mean;
    float diff1_std = sqrtf(diff1_var + 1e-8f);

    // second differences
    float diff2_sum = 0.0f, diff2_sum2 = 0.0f;
    for (int i = 2; i < n; i++) {
        float d = (float)x[i] - 2.0f * (float)x[i - 1] + (float)x[i - 2];
        diff2_sum += d;
        diff2_sum2 += d * d;
    }
    float diff2_mean = diff2_sum / (n - 2);
    float diff2_var = diff2_sum2 / (n - 2) - diff2_mean * diff2_mean;
    float diff2_std = sqrtf(diff2_var + 1e-8f);

    // level shift: mean first half - mean second half
    int half = n / 2;
    float sum_first = 0.0f, sum_second = 0.0f;
    float sum_first2 = 0.0f, sum_second2 = 0.0f;
    for (int i = 0; i < half; i++) {
        float v = (float)x[i];
        sum_first += v;
        sum_first2 += v * v;
    }
    for (int i = half; i < n; i++) {
        float v = (float)x[i];
        sum_second += v;
        sum_second2 += v * v;
    }
    float mean_first = sum_first / half;
    float mean_second = sum_second / half;
    float level_shift = mean_first - mean_second;
    float var_first = sum_first2 / half - mean_first * mean_first;
    float var_second = sum_second2 / half - mean_second * mean_second;
    float var_ratio = logf(var_first / (var_second + 1e-8f) + 1e-8f);

    // high-frequency energy: sum of squared first differences
    float hf_energy = diff1_sq_sum;

    // store features in fixed order
    feat[0] = mean;
    feat[1] = std;
    feat[2] = mx;
    feat[3] = mn;
    feat[4] = mad;
    feat[5] = (float)zc;
    feat[6] = acf[0];
    feat[7] = acf[1];
    feat[8] = acf[2];
    feat[9] = diff1_mean;
    feat[10] = diff1_std;
    feat[11] = diff1_max;
    feat[12] = diff1_min;
    feat[13] = diff2_mean;
    feat[14] = diff2_std;
    feat[15] = level_shift;
    feat[16] = var_ratio;
    feat[17] = hf_energy;
    feat[18] = diff1_abs_max;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 19 || C != 2 || (H != 0 && H != 16)) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *feat_mean = ptr; ptr += F;
    const float *feat_std = ptr; ptr += F;
    const float *W1 = ptr; ptr += F * (H ? H : C);
    const float *b1 = ptr; ptr += (H ? H : C);
    const float *W2 = NULL, *b2 = NULL;
    if (H) {
        W2 = ptr; ptr += H * C;
        b2 = ptr; ptr += C;
    }
    // validate total size
    long expected = 16 + 4L * (F + F + F * (H ? H : C) + (H ? H : C) + (H ? H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[19];
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // standardize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        if (H) {
            // hidden layer
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[f * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                scores[c] = sum;
            }
        } else {
            // linear
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[f * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```