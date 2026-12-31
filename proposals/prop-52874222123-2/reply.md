```hypothesis
Anomaly detection in quantized sinusoids benefits from global statistical features (mean, std, autocorrelation, zero-crossings, etc.) that capture spikes, level shifts, and frequency changes. A logistic regression on 12 such handcrafted features should outperform the per-byte linear model (label-linear) because it aggregates temporal information, and it will be faster than a CNN because it has far fewer operations per item. If dev accuracy is below 0.9695 (label-linear's best), the features are insufficient and we need more complex temporal modeling.
```

```python
import json, math, struct, sys
import numpy as np

# 12 handcrafted features per 64-sample window
FEATURES = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def byte_to_float(b):
    # (x+4)/8*255 -> x = (byte/255)*8 - 4
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feat = np.zeros((n, FEATURES), dtype=np.float32)
    X = byte_to_float(X_bytes)
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std()
        feat[i, 0] = mu
        feat[i, 1] = sd
        feat[i, 2] = x.max()
        feat[i, 3] = x.min()
        feat[i, 4] = np.abs(x - mu).max()
        half = 32
        feat[i, 5] = x[:half].mean() - x[half:].mean()
        feat[i, 6] = x[:half].std() - x[half:].std()
        # autocorrelation at lag 1
        xc = x - mu
        denom = (xc * xc).sum()
        if denom > 0:
            feat[i, 7] = (xc[:-1] * xc[1:]).sum() / denom
        else:
            feat[i, 7] = 0.0
        # zero crossings of xc
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feat[i, 8] = zc
        # first differences
        diff = x[1:] - x[:-1]
        feat[i, 9] = np.abs(diff).mean()
        feat[i, 10] = np.abs(diff).max()
        # energy in high freq (sum of squared first differences)
        feat[i, 11] = (diff * diff).sum()
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    C = 2

    # Compute features
    Z = compute_features(X_bytes)
    # Standardize features
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    # Logistic regression (two-class softmax)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (FEATURES, C)) * math.sqrt(6.0 / FEATURES)).astype(np.float32)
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
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    # magic, n_features, n_classes, feature_means[12], feature_stds[12], weights[12][2], bias[2]
    out = struct.pack("<3i", MAGIC, FEATURES, C)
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

static void compute_features(const unsigned char *win, float *feat,
                             const float *f_mean, const float *f_std) {
    // Convert 64 bytes to float in [-4,4]
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (win[i] / 255.0f) * 8.0f - 4.0f;
    }
    float mu = 0.0f, sd = 0.0f;
    for (int i = 0; i < 64; i++) mu += x[i];
    mu /= 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mu;
        sd += d * d;
    }
    sd = sqrtf(sd / 64.0f);

    feat[0] = mu;
    feat[1] = sd;

    float maxv = x[0], minv = x[0], max_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
        float dev = fabsf(x[i] - mu);
        if (dev > max_dev) max_dev = dev;
    }
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = max_dev;

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += x[i];
    for (int i = 32; i < 64; i++) sum_second += x[i];
    feat[5] = sum_first / 32.0f - sum_second / 32.0f;

    float var_first = 0.0f, var_second = 0.0f;
    float mu_first = sum_first / 32.0f, mu_second = sum_second / 32.0f;
    for (int i = 0; i < 32; i++) {
        float d = x[i] - mu_first;
        var_first += d * d;
    }
    for (int i = 32; i < 64; i++) {
        float d = x[i] - mu_second;
        var_second += d * d;
    }
    feat[6] = sqrtf(var_first / 32.0f) - sqrtf(var_second / 32.0f);

    // autocorrelation lag 1
    float num = 0.0f, denom = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d1 = x[i] - mu;
        float d2 = x[i+1] - mu;
        num += d1 * d2;
        denom += d1 * d1;
    }
    feat[7] = (denom > 0.0f) ? num / denom : 0.0f;

    // zero crossings of (x - mu)
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        float d1 = x[i] - mu;
        float d2 = x[i+1] - mu;
        if (d1 * d2 < 0.0f) zc++;
    }
    feat[8] = (float)zc;

    // first differences
    float diff_sum = 0.0f, diff_max = 0.0f, diff_sq_sum = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = x[i+1] - x[i];
        float ad = fabsf(d);
        diff_sum += ad;
        if (ad > diff_max) diff_max = ad;
        diff_sq_sum += d * d;
    }
    feat[9] = diff_sum / 63.0f;
    feat[10] = diff_max;
    feat[11] = diff_sq_sum;

    // standardize
    for (int i = 0; i < 12; i++) {
        feat[i] = (feat[i] - f_mean[i]) / f_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (12 + 12 + 12*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + 12;
    const float *W = f_std + 12;          // 12 x 2
    const float *b = W + 24;              // 2

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, f_mean, f_std);
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int j = 0; j < 12; j++) sum += feat[j] * W[j * 2 + c];
            logits[c] = sum;
        }
        // softmax argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```