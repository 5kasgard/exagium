```hypothesis
The anomaly task presents 64-sample quantized sinusoids with three anomaly types: spikes, level shifts, and frequency changes. Label-linear uses only per-position z-scored bytes, missing temporal structure. We propose "anomstat": a linear model on 16 handcrafted features (mean, std, min, max, max-deviation, 1st/2nd difference statistics, zero-crossing rates, and autocorrelations at lags 1-3). These features directly target the anomaly signatures: spikes inflate high-order differences, level shifts alter mean and low-order differences, frequency changes modify autocorrelations and zero-crossings. Logistic regression on normalized features should exceed label-linear's 0.9695 accuracy with minimal inference cost (~500 FLOPs/item). Failure to beat 0.9695 indicates the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
F = 16  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x_bytes):
    """x_bytes: length-64 bytes object, returns float32 array of 16 features."""
    x = np.frombuffer(x_bytes, dtype=np.uint8).astype(np.float32)
    # convert to approximate original signal range [-4, 4]
    x = (x / 255.0) * 8.0 - 4.0
    n = len(x)
    # 1-5: basic stats
    mean_x = x.mean()
    std_x = x.std() + 1e-8
    max_x = x.max()
    min_x = x.min()
    max_abs_dev = np.abs(x - mean_x).max()
    # first differences
    diff = x[1:] - x[:-1]  # length 63
    mean_diff = diff.mean()
    std_diff = diff.std() + 1e-8
    max_abs_diff = np.abs(diff).max()
    # second differences
    diff2 = diff[1:] - diff[:-1]  # length 62
    mean_diff2 = diff2.mean()
    std_diff2 = diff2.std() + 1e-8
    max_abs_diff2 = np.abs(diff2).max()
    # zero-crossing rates
    zero_cross_x = np.sum(x[:-1] * x[1:] < 0) / 63.0
    zero_cross_diff = np.sum(diff[:-1] * diff[1:] < 0) / 62.0
    # autocorrelations
    denom = np.sum(x * x) + 1e-8
    ac1 = np.sum(x[:-1] * x[1:]) / denom
    ac2 = np.sum(x[:-2] * x[2:]) / denom
    ac3 = np.sum(x[:-3] * x[3:]) / denom
    feats = np.array([
        mean_x, std_x, max_x, min_x, max_abs_dev,
        mean_diff, std_diff, max_abs_diff,
        mean_diff2, std_diff2, max_abs_diff2,
        zero_cross_x, zero_cross_diff,
        ac1, ac2, ac3
    ], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X_bytes = train_in
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    C = card["classes"]
    n = len(X_bytes)
    # extract features
    Z = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        Z[i] = extract_features(X_bytes[i])
    # normalize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-8
    Z = (Z - feat_mean) / feat_std
    # train logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # save weights
    out = struct.pack("<3i", MAGIC, F, C)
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

static void compute_features(const unsigned char *bytes, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float mean_x = 0.0f;
    for (int i = 0; i < 64; i++) mean_x += x[i];
    mean_x /= 64.0f;

    float std_x = 0.0f, max_x = x[0], min_x = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean_x;
        std_x += d * d;
        if (x[i] > max_x) max_x = x[i];
        if (x[i] < min_x) min_x = x[i];
    }
    std_x = sqrtf(std_x / 64.0f) + 1e-8f;

    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float ad = fabsf(x[i] - mean_x);
        if (ad > max_abs_dev) max_abs_dev = ad;
    }

    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = x[i+1] - x[i];
    float mean_diff = 0.0f, std_diff = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) mean_diff += diff[i];
    mean_diff /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff[i] - mean_diff;
        std_diff += d * d;
        float ad = fabsf(diff[i]);
        if (ad > max_abs_diff) max_abs_diff = ad;
    }
    std_diff = sqrtf(std_diff / 63.0f) + 1e-8f;

    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    float mean_diff2 = 0.0f, std_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_diff2 += diff2[i];
    mean_diff2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i] - mean_diff2;
        std_diff2 += d * d;
        float ad = fabsf(diff2[i]);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    std_diff2 = sqrtf(std_diff2 / 62.0f) + 1e-8f;

    int zc_x = 0, zc_diff = 0;
    for (int i = 0; i < 63; i++) if (x[i] * x[i+1] < 0.0f) zc_x++;
    for (int i = 0; i < 62; i++) if (diff[i] * diff[i+1] < 0.0f) zc_diff++;
    float zero_cross_x = zc_x / 63.0f;
    float zero_cross_diff = zc_diff / 62.0f;

    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += x[i] * x[i];
    denom += 1e-8f;
    float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += x[i] * x[i+1];
    for (int i = 0; i < 62; i++) ac2 += x[i] * x[i+2];
    for (int i = 0; i < 61; i++) ac3 += x[i] * x[i+3];
    ac1 /= denom; ac2 /= denom; ac3 /= denom;

    feats[0] = mean_x; feats[1] = std_x; feats[2] = max_x; feats[3] = min_x;
    feats[4] = max_abs_dev;
    feats[5] = mean_diff; feats[6] = std_diff; feats[7] = max_abs_diff;
    feats[8] = mean_diff2; feats[9] = std_diff2; feats[10] = max_abs_diff2;
    feats[11] = zero_cross_x; feats[12] = zero_cross_diff;
    feats[13] = ac1; feats[14] = ac2; feats[15] = ac3;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 12 || hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (F * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *feat_mean = (float *)(hdr + 3);
    float *feat_std = feat_mean + F;
    float *W = feat_std + F;
    float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16], norm_feats[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) norm_feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += norm_feats[j] * W[j * C + c];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```