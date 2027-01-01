```hypothesis
Family: anomaly-stats. Extract 16 handcrafted temporal features (mean, std, max deviation, level-shift, autocorrelation, spike counts, total variation, zero-crossings) from each 64-byte window, then train a binary logistic regression with L2 regularization. This captures the injected spike, level shift, and frequency change anomalies better than per-byte linear models. If dev accuracy does not exceed label-linear by at least 1%, the features are insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16  # number of features
C = 2   # classes
MAGIC = 0x414E4F4D  # "ANOM"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(window_bytes):
    """Convert 64 uint8 bytes to float32 array of dequantized values."""
    arr = np.frombuffer(window_bytes, dtype=np.uint8).astype(np.float32)
    return arr * (8.0 / 255.0) - 4.0


def compute_features(x):
    """x: float32 array of length 64. Returns float32 array of length F."""
    n = len(x)
    mean = x.mean()
    std = x.std()
    if std == 0:
        std = 1.0
    # 1 mean, 2 std
    feats = [mean, std]
    # 3 max absolute deviation from mean
    feats.append(np.max(np.abs(x - mean)))
    # 4 max, 5 min
    feats.append(x.max())
    feats.append(x.min())
    # 6 level shift: mean first half - mean second half
    half = n // 2
    feats.append(x[:half].mean() - x[half:].mean())
    # 7 std difference
    feats.append(x[:half].std() - x[half:].std())
    # 8 autocorrelation lag 1
    xc = x - mean
    denom = np.dot(xc, xc)
    if denom > 0:
        acf1 = np.dot(xc[:-1], xc[1:]) / denom
    else:
        acf1 = 0.0
    feats.append(acf1)
    # 9 autocorrelation lag 2
    if denom > 0 and n > 2:
        acf2 = np.dot(xc[:-2], xc[2:]) / denom
    else:
        acf2 = 0.0
    feats.append(acf2)
    # 10 spike count high: > mean + 3*std
    feats.append(float(np.sum(x > mean + 3 * std)))
    # 11 spike count low: < mean - 3*std
    feats.append(float(np.sum(x < mean - 3 * std)))
    # 12 range
    feats.append(x.max() - x.min())
    # 13 total variation
    tv = np.sum(np.abs(np.diff(x)))
    feats.append(tv)
    # 14 mean absolute difference
    feats.append(tv / (n - 1))
    # 15 max absolute difference
    feats.append(np.max(np.abs(np.diff(x))))
    # 16 zero crossings
    zc = np.sum((x[:-1] * x[1:]) <= 0)
    feats.append(float(zc))
    return np.array(feats, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_bytes = records(train_in)
    y_bytes = records(train_key)
    n = len(X_bytes)
    assert n == len(y_bytes)

    # Compute features for all windows
    Z = np.zeros((n, F), dtype=np.float32)
    for i, wb in enumerate(X_bytes):
        x = dequantize(wb)
        Z[i] = compute_features(x)

    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z_norm = (Z - feat_mean) / feat_std

    # Logistic regression (linear) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights file
    # header: magic, F, C
    # then: feat_mean[F], feat_std[F], W[F*C], b[C]
    header = struct.pack("<3I", MAGIC, F, C)
    body = (
        feat_mean.astype("<f4").tobytes()
        + feat_std.astype("<f4").tobytes()
        + W.astype("<f4").tobytes()
        + b.astype("<f4").tobytes()
    )
    open(weights_out, "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* anomaly-stats inference: ./infer weights.bin in.rec N */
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

static void compute_features(const unsigned char *window, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = window[i] * (8.0f / 255.0f) - 4.0f;
    }
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float max_abs_dev = 0.0f;
    float max_val = x[0], min_val = x[0];
    for (int i = 0; i < 64; i++) {
        float d = fabsf(x[i] - mean);
        if (d > max_abs_dev) max_abs_dev = d;
        if (x[i] > max_val) max_val = x[i];
        if (x[i] < min_val) min_val = x[i];
    }

    float mean_first = 0.0f, mean_second = 0.0f;
    float var_first = 0.0f, var_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_second += x[i];
    mean_first /= 32.0f; mean_second /= 32.0f;
    for (int i = 0; i < 32; i++) {
        float d = x[i] - mean_first;
        var_first += d * d;
    }
    for (int i = 32; i < 64; i++) {
        float d = x[i] - mean_second;
        var_second += d * d;
    }
    float std_first = sqrtf(var_first / 32.0f);
    float std_second = sqrtf(var_second / 32.0f);

    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];

    float acf1 = 0.0f, acf2 = 0.0f;
    if (denom > 0.0f) {
        float num1 = 0.0f;
        for (int i = 0; i < 63; i++) num1 += xc[i] * xc[i + 1];
        acf1 = num1 / denom;
        float num2 = 0.0f;
        for (int i = 0; i < 62; i++) num2 += xc[i] * xc[i + 2];
        acf2 = num2 / denom;
    }

    int spike_high = 0, spike_low = 0;
    float threshold_high = mean + 3.0f * std;
    float threshold_low = mean - 3.0f * std;
    for (int i = 0; i < 64; i++) {
        if (x[i] > threshold_high) spike_high++;
        if (x[i] < threshold_low) spike_low++;
    }

    float range = max_val - min_val;

    float tv = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(x[i + 1] - x[i]);
        tv += d;
        if (d > max_abs_diff) max_abs_diff = d;
    }
    float mean_abs_diff = tv / 63.0f;

    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        if (x[i] * x[i + 1] <= 0.0f) zero_cross++;
    }

    feats[0] = mean;
    feats[1] = std;
    feats[2] = max_abs_dev;
    feats[3] = max_val;
    feats[4] = min_val;
    feats[5] = mean_first - mean_second;
    feats[6] = std_first - std_second;
    feats[7] = acf1;
    feats[8] = acf2;
    feats[9] = (float)spike_high;
    feats[10] = (float)spike_low;
    feats[11] = range;
    feats[12] = tv;
    feats[13] = mean_abs_diff;
    feats[14] = max_abs_diff;
    feats[15] = (float)zero_cross;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 16 || C != 2) { fprintf(stderr, "unexpected F or C\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(wb + 12);
    float *feat_std = feat_mean + F;
    float *W = feat_std + F;
    float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16], feats_norm[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int f = 0; f < F; f++) {
            feats_norm[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) {
                sum += feats_norm[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```