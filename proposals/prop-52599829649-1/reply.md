```hypothesis
Family: label-statlog. Anomalies (spike, level shift, frequency change) create distinct statistical signatures in 64-sample windows. A logistic regression on 12 handcrafted features (mean, std, max, min, range, half-window mean diff, max abs deviation from median, zero-crossing rate, lag-1 autocorrelation, mean absolute difference, skewness, kurtosis) captures these non-linearities better than per-byte linear models. It uses far fewer parameters (12*2+2=26 vs 64*256*2) so inference is faster. Failure: if feature distributions overlap heavily between classes, accuracy matches or falls below label-linear.
```
```python
import json, math, struct, sys
import numpy as np

# hyperparameters (same as label-linear for comparability)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C47  # "SLTG"
N_FEATURES = 12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(bytes_arr):
    """bytes_arr: (64,) uint8 -> (12,) float32 features"""
    x = bytes_arr.astype(np.float32) - 127.5  # centered
    # 1 mean, 2 std, 3 max, 4 min, 5 range
    mean = x.mean()
    std = x.std()  # ddof=0
    xmax = x.max()
    xmin = x.min()
    rng = xmax - xmin
    # 6 half-window mean diff
    half = len(x)//2
    mean_diff = x[:half].mean() - x[half:].mean()
    # 7 max abs deviation from median
    med = np.median(x)
    max_abs_dev = np.abs(x - med).max()
    # 8 zero-crossing rate
    zc = ((x[:-1] * x[1:]) < 0).sum() / (len(x)-1)
    # 9 lag-1 autocorrelation
    if std > 1e-6:
        acf1 = np.sum(x[:-1] * x[1:]) / np.sum(x * x)
    else:
        acf1 = 0.0
    # 10 mean absolute difference
    mad = np.abs(np.diff(x)).mean()
    # 11 skewness, 12 kurtosis
    if std > 1e-6:
        z = (x - mean) / std
        skew = (z**3).mean()
        kurt = (z**4).mean() - 3.0
    else:
        skew = 0.0
        kurt = 0.0
    return np.array([mean, std, xmax, xmin, rng, mean_diff, max_abs_dev, zc, acf1, mad, skew, kurt], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and all(t == "ordinal" for t in card["input"]["types"])

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # feature matrix
    X_feat = np.stack([extract_features(X_bytes[i]) for i in range(n)])
    # normalize
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std < 1e-6] = 1.0
    X = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # logistic regression weights: (n_features, C), bias: (C,)
    W = (rng.uniform(-1, 1, (N_FEATURES, C)) * math.sqrt(6.0 / N_FEATURES)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # pack weights.bin
    # header: magic, n_features, n_classes
    # then: feat_mean[12], feat_std[12], W[12*C], b[C] all float32 little-endian
    out = struct.pack("<3I", MAGIC, N_FEATURES, C)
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

// compute 12 features from 64 bytes (centered at 127.5)
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)bytes[i] - 127.5f;

    // 1 mean, 2 std, 3 max, 4 min, 5 range
    float mean = 0.0f, maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        mean += x[i];
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d*d;
    }
    float std = sqrtf(var / 64.0f);
    float rng = maxv - minv;

    // 6 half-window mean diff
    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < 32; i++) mean1 += x[i];
    for (int i = 32; i < 64; i++) mean2 += x[i];
    mean1 /= 32.0f; mean2 /= 32.0f;
    float mean_diff = mean1 - mean2;

    // 7 max abs deviation from median
    // median of 64: sort copy
    float sorted[64];
    memcpy(sorted, x, sizeof(sorted));
    for (int i = 0; i < 64; i++) {
        for (int j = i+1; j < 64; j++) if (sorted[j] < sorted[i]) { float t=sorted[i]; sorted[i]=sorted[j]; sorted[j]=t; }
    }
    float med = (sorted[31] + sorted[32]) * 0.5f;
    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(x[i] - med);
        if (d > max_abs_dev) max_abs_dev = d;
    }

    // 8 zero-crossing rate
    int zc = 0;
    for (int i = 0; i < 63; i++) if (x[i] * x[i+1] < 0) zc++;
    float zcr = zc / 63.0f;

    // 9 lag-1 autocorrelation
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) num += x[i] * x[i+1];
    for (int i = 0; i < 64; i++) den += x[i] * x[i];
    float acf1 = (den > 1e-6f) ? num / den : 0.0f;

    // 10 mean absolute difference
    float mad = 0.0f;
    for (int i = 0; i < 63; i++) mad += fabsf(x[i+1] - x[i]);
    mad /= 63.0f;

    // 11 skewness, 12 kurtosis
    float skew = 0.0f, kurt = 0.0f;
    if (std > 1e-6f) {
        float m3 = 0.0f, m4 = 0.0f;
        for (int i = 0; i < 64; i++) {
            float z = (x[i] - mean) / std;
            m3 += z*z*z;
            m4 += z*z*z*z;
        }
        skew = m3 / 64.0f;
        kurt = m4 / 64.0f - 3.0f;
    }

    feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv; feat[4] = rng;
    feat[5] = mean_diff; feat[6] = max_abs_dev; feat[7] = zcr; feat[8] = acf1;
    feat[9] = mad; feat[10] = skew; feat[11] = kurt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t*)wb;
    if (hdr[0] != 0x53544C47) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 12 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    // layout: float feat_mean[12], feat_std[12], W[12*2], b[2]
    float *feat_mean = (float*)(hdr + 3);
    float *feat_std = feat_mean + 12;
    float *W = feat_std + 12;
    float *b = W + 12*2;
    long expected = 12 + 12*4 + 12*2*4 + 2*4; // bytes after header
    if (nw != 12 + expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int f = 0; f < 12; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        // logits
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int f = 0; f < 12; f++) sum += feat[f] * W[f*2 + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```