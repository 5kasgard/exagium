```hypothesis
Family: label-anomfeat. Hand-crafted temporal/spectral features (16 dims: moments, differences, half-window stats, autocorrelations, zero crossings, energy ratios) + logistic regression. Beats label-linear by capturing the three anomaly types (spike, level shift, frequency change) that per-position features miss. Model is tiny (~300 bytes vs 128 KB) and inference is fast (O(64) feature compute + 32 mul-adds). Failure: if anomalies are more subtle than 6-8 sd or quantization destroys feature discriminability.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_CLASSES = 16, 2
MAGIC = 0x414E4F4D  # "MONA" little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(bytes_64):
    # bytes_64: np.array (64,) uint8
    x = bytes_64.astype(np.float32) / 255.0 * 8.0 - 4.0  # (64,)
    feat = np.zeros(N_FEAT, np.float32)
    # 0: mean, 1: variance
    feat[0] = x.mean()
    x_centered = x - feat[0]
    feat[1] = np.dot(x_centered, x_centered) / 64.0
    # 2: max abs first diff, 3: max abs second diff
    diff1 = x[1:] - x[:-1]
    feat[2] = np.abs(diff1).max()
    diff2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    feat[3] = np.abs(diff2).max()
    # 4: mean diff halves, 5: var diff halves
    feat[4] = x[:32].mean() - x[32:].mean()
    feat[5] = (x[:32] - x[:32].mean()).var() - (x[32:] - x[32:].mean()).var()
    # 6-10: autocorr lags 1,2,4,8,16
    denom = np.dot(x_centered, x_centered) + 1e-8
    for idx, lag in enumerate([1, 2, 4, 8, 16]):
        num = np.dot(x_centered[lag:], x_centered[:-lag])
        feat[6 + idx] = num / denom
    # 11: zero crossings
    feat[11] = np.sum(x_centered[1:] * x_centered[:-1] < 0).astype(np.float32)
    # 12: high freq energy ratio
    feat[12] = np.dot(diff1, diff1) / (np.dot(x, x) + 1e-8)
    # 13: range
    feat[13] = x.max() - x.min()
    # 14: mean abs first diff
    feat[14] = np.abs(diff1).mean()
    # 15: total energy
    feat[15] = np.dot(x, x)
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    # load training data
    train_recs = records(sys.argv[2])
    train_keys = records(sys.argv[3])
    n = len(train_recs)
    assert n == len(train_keys)
    # extract features
    X = np.zeros((n, N_FEAT), np.float32)
    for i, rec in enumerate(train_recs):
        assert len(rec) == d
        X[i] = extract_features(np.frombuffer(rec, dtype=np.uint8))
    y = np.array([k[0] for k in train_keys], dtype=np.int64)
    # standardize features
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (X - feat_mean) / feat_std  # (n, 16)
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASSES)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASSES, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)  # (batch, C)
            # gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASSES)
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

static void extract_features(const unsigned char *bytes64, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = bytes64[i] / 255.0f * 8.0f - 4.0f;
    // mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    feat[0] = mean;
    // variance
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    var /= 64.0f;
    feat[1] = var;
    // first and second differences
    float diff1[63], diff2[62];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    for (int i = 0; i < 62; i++) diff2[i] = x[i+2] - 2.0f * x[i+1] + x[i];
    // max abs first diff
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) { float a = fabsf(diff1[i]); if (a > max_abs_diff1) max_abs_diff1 = a; }
    feat[2] = max_abs_diff1;
    // max abs second diff
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) { float a = fabsf(diff2[i]); if (a > max_abs_diff2) max_abs_diff2 = a; }
    feat[3] = max_abs_diff2;
    // half-window stats
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_second += x[i];
    mean_first /= 32.0f; mean_second /= 32.0f;
    feat[4] = mean_first - mean_second;
    float var_first = 0.0f, var_second = 0.0f;
    for (int i = 0; i < 32; i++) { float d = x[i] - mean_first; var_first += d * d; }
    for (int i = 32; i < 64; i++) { float d = x[i] - mean_second; var_second += d * d; }
    var_first /= 32.0f; var_second /= 32.0f;
    feat[5] = var_first - var_second;
    // autocorrelations
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    denom += 1e-8f;
    int lags[5] = {1, 2, 4, 8, 16};
    for (int li = 0; li < 5; li++) {
        int lag = lags[li];
        float num = 0.0f;
        for (int i = lag; i < 64; i++) num += xc[i] * xc[i - lag];
        feat[6 + li] = num / denom;
    }
    // zero crossings
    int zc = 0;
    for (int i = 1; i < 64; i++) if (xc[i] * xc[i-1] < 0.0f) zc++;
    feat[11] = (float)zc;
    // high freq energy ratio
    float num_hf = 0.0f, den_hf = 0.0f;
    for (int i = 0; i < 63; i++) num_hf += diff1[i] * diff1[i];
    for (int i = 0; i < 64; i++) den_hf += x[i] * x[i];
    feat[12] = num_hf / (den_hf + 1e-8f);
    // range
    float xmin = x[0], xmax = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < xmin) xmin = x[i]; if (x[i] > xmax) xmax = x[i]; }
    feat[13] = xmax - xmin;
    // mean abs first diff
    float mean_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_abs_diff1 += fabsf(diff1[i]);
    mean_abs_diff1 /= 63.0f;
    feat[14] = mean_abs_diff1;
    // total energy
    feat[15] = den_hf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 16 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    if (nw != 276) { fprintf(stderr, "bad weights size %ld != 276\n", nw); return 3; }
    float *feat_mean = (float *)(hd + 3);
    float *feat_std = feat_mean + 16;
    float *W = feat_std + 16;
    float *b = W + 32;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int j = 0; j < 16; j++) z[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < 16; j++) {
            scores[0] += z[j] * W[j * 2 + 0];
            scores[1] += z[j] * W[j * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```