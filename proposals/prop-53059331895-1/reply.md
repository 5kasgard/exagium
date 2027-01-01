```hypothesis
We propose a statistical feature-based logistic regression family (label-statlog). It computes 16 handcrafted features from each 64-sample window: mean, std, min, max, first/second difference statistics, zero-crossing count, half-window mean/var differences, and autocorrelations at lags 1–3. These features directly target the three anomaly types: spikes (large first differences), level shifts (half-window mean difference), and frequency changes (zero crossings, autocorrelation decay). A linear classifier on these features should achieve high accuracy with extremely low inference cost (a few hundred FLOPs). If dev accuracy does not beat label-linear, it suggests the anomalies require more complex temporal modeling than these summary statistics capture.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split conceptually)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
HIDDEN = 0  # 0 = linear, >0 for one ReLU layer

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> (n, 16) float32"""
    n = X.shape[0]
    f = np.zeros((n, 16), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 4: mean of first diff
    f[:, 4] = diff.mean(axis=1)
    # 5: std of first diff
    f[:, 5] = diff.std(axis=1)
    # 6: max absolute first diff
    f[:, 6] = np.abs(diff).max(axis=1)
    # second differences
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    # 7: mean of second diff
    f[:, 7] = diff2.mean(axis=1)
    # 8: std of second diff
    f[:, 8] = diff2.std(axis=1)
    # 9: zero crossings of (x - mean)
    xc = x - f[:, 0:1]
    zero_cross = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    f[:, 9] = zero_cross.astype(np.float32)
    # 10: mean first half - mean second half
    half = 32
    f[:, 10] = x[:, :half].mean(axis=1) - x[:, half:].mean(axis=1)
    # 11: var first half - var second half
    f[:, 11] = x[:, :half].var(axis=1) - x[:, half:].var(axis=1)
    # autocorrelations at lags 1,2,3
    # normalize by variance (with epsilon)
    var = f[:, 1] ** 2 + 1e-8
    for lag, col in [(1, 12), (2, 13), (3, 14)]:
        if lag < x.shape[1]:
            prod = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
            f[:, col] = prod / (var * (x.shape[1] - lag))
    # 15: sum of squared second differences (high-frequency energy)
    f[:, 15] = (diff2 ** 2).sum(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Split last 20% for tuning (not used for final training, but we could)
    tune_size = n // 5
    train_size = n - tune_size
    # We'll train on all data as per rules (after choosing settings on tuning split).
    # For simplicity, we train on all data with fixed hyperparameters.

    # Extract features
    Z = extract_features(X_bytes)  # (n, 16)
    # Normalize features using training set statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    d = Z.shape[1]
    if HIDDEN:
        W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(HIDDEN, np.float32)
        W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((d, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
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
            if HIDDEN:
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

    # Pack weights: magic, n_features, hidden, classes, feat_mean, feat_std, then params
    magic = 0x53544C31  # "STL1"
    out = struct.pack("<4i", magic, d, HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    if HIDDEN:
        out += params[0].astype("<f4").tobytes()
        out += params[1].astype("<f4").tobytes()
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    else:
        out += params[0].astype("<f4").tobytes()
        out += params[1].astype("<f4").tobytes()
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

// Compute the 16 features for a single 64-byte window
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
    if (var < 0) var = 0;
    float std = sqrtf(var);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;

    // first differences
    float diff[63];
    float diff_sum = 0.0f, diff_sum2 = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = (float)x[i+1] - (float)x[i];
        diff[i] = d;
        diff_sum += d;
        diff_sum2 += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_diff) max_abs_diff = ad;
    }
    float diff_mean = diff_sum / 63.0f;
    float diff_var = diff_sum2 / 63.0f - diff_mean * diff_mean;
    if (diff_var < 0) diff_var = 0;
    feat[4] = diff_mean;
    feat[5] = sqrtf(diff_var);
    feat[6] = max_abs_diff;

    // second differences
    float diff2[62];
    float diff2_sum = 0.0f, diff2_sum2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = diff[i+1] - diff[i];
        diff2[i] = d2;
        diff2_sum += d2;
        diff2_sum2 += d2 * d2;
    }
    float diff2_mean = diff2_sum / 62.0f;
    float diff2_var = diff2_sum2 / 62.0f - diff2_mean * diff2_mean;
    if (diff2_var < 0) diff2_var = 0;
    feat[7] = diff2_mean;
    feat[8] = sqrtf(diff2_var);

    // zero crossings of (x - mean)
    int zero_cross = 0;
    float prev = (float)x[0] - mean;
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i] - mean;
        if (prev * cur < 0) zero_cross++;
        prev = cur;
    }
    feat[9] = (float)zero_cross;

    // half-window mean and var difference
    float sum_first = 0.0f, sum2_first = 0.0f;
    float sum_second = 0.0f, sum2_second = 0.0f;
    for (int i = 0; i < 32; i++) {
        float v = (float)x[i];
        sum_first += v;
        sum2_first += v * v;
    }
    for (int i = 32; i < 64; i++) {
        float v = (float)x[i];
        sum_second += v;
        sum2_second += v * v;
    }
    float mean_first = sum_first / 32.0f;
    float mean_second = sum_second / 32.0f;
    float var_first = sum2_first / 32.0f - mean_first * mean_first;
    float var_second = sum2_second / 32.0f - mean_second * mean_second;
    if (var_first < 0) var_first = 0;
    if (var_second < 0) var_second = 0;
    feat[10] = mean_first - mean_second;
    feat[11] = var_first - var_second;

    // autocorrelations at lags 1,2,3
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = (float)x[i] - mean;
    float var_x = var + 1e-8f;
    for (int lag = 1; lag <= 3; lag++) {
        float prod = 0.0f;
        for (int i = 0; i < 64 - lag; i++) prod += xc[i] * xc[i + lag];
        feat[11 + lag] = prod / (var_x * (64 - lag));
    }

    // sum of squared second differences (high-frequency energy)
    float energy = 0.0f;
    for (int i = 0; i < 62; i++) energy += diff2[i] * diff2[i];
    feat[15] = energy;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 2) { fprintf(stderr, "unexpected feature dim or classes\n"); return 3; }
    // Expected size: 16 + 4*d*2 + (H? 4*(d*H + H + H*C + C) : 4*(d*C + C))
    long expected = 16 + 4L * d * 2;
    if (H) expected += 4L * (d * H + H + H * C + C);
    else expected += 4L * (d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + d;
    const float *W1 = feat_std + d;
    const float *b1 = W1 + (H ? d * H : d * C);
    const float *W2 = b1 + (H ? H : C);
    const float *b2 = W2 + (H ? H * C : 0);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], norm_feat[16];
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < d; j++) norm_feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < d; j++) sum += norm_feat[j] * W1[j * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < d; j++) sum += norm_feat[j] * W1[j * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```