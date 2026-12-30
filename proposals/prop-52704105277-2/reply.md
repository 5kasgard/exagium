```hypothesis
Family: label-stat. Computes 16 hand-crafted statistical features (mean, variance, min, max, range, mean/max/var of first differences, lag-1 autocorrelation, skewness, kurtosis, half-window means/variances, zero-crossings) from each 64-byte window, then trains a logistic regression. These features directly capture the three anomaly types: spikes (max abs diff), level shifts (half-window mean diff), frequency changes (autocorr, zero-crossings). The linear model on 16 features is much faster than label-linear's 64-byte lookup tables (≈32 vs 32768 multiply-adds) and should be more accurate. If dev accuracy ≤ label-linear, the feature set is insufficient for the anomaly signatures.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x54415453  # 'STAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    feats[:,0] = Xf.mean(axis=1)
    feats[:,1] = Xf.var(axis=1)
    feats[:,2] = Xf.min(axis=1)
    feats[:,3] = Xf.max(axis=1)
    feats[:,4] = feats[:,3] - feats[:,2]
    feats[:,11] = Xf[:,:32].mean(axis=1)
    feats[:,12] = Xf[:,32:].mean(axis=1)
    feats[:,13] = Xf[:,:32].var(axis=1)
    feats[:,14] = Xf[:,32:].var(axis=1)
    diff = Xf[:,1:] - Xf[:,:-1]
    abs_diff = np.abs(diff)
    feats[:,5] = abs_diff.mean(axis=1)
    feats[:,6] = abs_diff.max(axis=1)
    feats[:,7] = diff.var(axis=1)
    mu = feats[:,0:1]
    xc = Xf - mu
    num = (xc[:,:-1] * xc[:,1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1)
    feats[:,8] = num / (den + 1e-8)
    std = np.sqrt(feats[:,1] + 1e-8)
    feats[:,9] = ((xc**3).mean(axis=1)) / (std**3 + 1e-8)
    feats[:,10] = ((xc**4).mean(axis=1)) / (std**4 + 1e-8) - 3.0
    sign = np.sign(diff)
    zc = (sign[:,:-1] * sign[:,1:] < 0).sum(axis=1)
    feats[:,15] = zc.astype(np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    Z = compute_features(X)
    n, d = Z.shape
    assert d == N_FEAT
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    out = struct.pack("<III", MAGIC, N_FEAT, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54415453) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_feat = hd[1];
    uint32_t n_class = hd[2];
    if (n_feat != 16 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    if (nw != 12 + (long)n_feat * 4 * 2 + (long)n_feat * n_class * 4 + n_class * 4) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float *mean = (float *)(wb + 12);
    float *std = mean + n_feat;
    float *W = std + n_feat;
    float *b = W + (long)n_feat * n_class;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        float feat[16];
        float sum = 0, sum2 = 0, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean_x = sum / 64.0f;
        float var_x = sum2 / 64.0f - mean_x * mean_x;
        if (var_x < 0) var_x = 0;
        feat[0] = mean_x;
        feat[1] = var_x;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;
        float sum_h1 = 0, sum2_h1 = 0, sum_h2 = 0, sum2_h2 = 0;
        for (int j = 0; j < 32; j++) { float v = xf[j]; sum_h1 += v; sum2_h1 += v*v; }
        for (int j = 32; j < 64; j++) { float v = xf[j]; sum_h2 += v; sum2_h2 += v*v; }
        float mean_h1 = sum_h1 / 32.0f;
        float var_h1 = sum2_h1 / 32.0f - mean_h1 * mean_h1; if (var_h1 < 0) var_h1 = 0;
        float mean_h2 = sum_h2 / 32.0f;
        float var_h2 = sum2_h2 / 32.0f - mean_h2 * mean_h2; if (var_h2 < 0) var_h2 = 0;
        feat[11] = mean_h1;
        feat[12] = mean_h2;
        feat[13] = var_h1;
        feat[14] = var_h2;
        float sum_abs_diff = 0, max_abs_diff = 0, sum_diff = 0, sum_diff2 = 0;
        float sum_autoc_num = 0;
        float skew_num = 0, kurt_num = 0;
        int zero_cross = 0;
        float prev = xf[0];
        float prev_diff = 0;
        float centered_prev = prev - mean_x;
        skew_num += centered_prev * centered_prev * centered_prev;
        kurt_num += centered_prev * centered_prev * centered_prev * centered_prev;
        for (int j = 1; j < 64; j++) {
            float cur = xf[j];
            float diff = cur - prev;
            float abs_diff = fabsf(diff);
            sum_abs_diff += abs_diff;
            if (abs_diff > max_abs_diff) max_abs_diff = abs_diff;
            sum_diff += diff;
            sum_diff2 += diff * diff;
            float centered_cur = cur - mean_x;
            sum_autoc_num += centered_prev * centered_cur;
            skew_num += centered_cur * centered_cur * centered_cur;
            kurt_num += centered_cur * centered_cur * centered_cur * centered_cur;
            if (j > 1) {
                if (prev_diff * diff < 0) zero_cross++;
            }
            prev_diff = diff;
            prev = cur;
            centered_prev = centered_cur;
        }
        feat[5] = sum_abs_diff / 63.0f;
        feat[6] = max_abs_diff;
        float var_diff = sum_diff2 / 63.0f - (sum_diff / 63.0f) * (sum_diff / 63.0f);
        if (var_diff < 0) var_diff = 0;
        feat[7] = var_diff;
        feat[8] = sum_autoc_num / (64.0f * var_x + 1e-8f);
        float std_x = sqrtf(var_x + 1e-8f);
        feat[9] = (skew_num / 64.0f) / (std_x * std_x * std_x + 1e-8f);
        feat[10] = (kurt_num / 64.0f) / (std_x * std_x * std_x * std_x + 1e-8f) - 3.0f;
        feat[15] = (float)zero_cross;
        for (int j = 0; j < 16; j++) {
            feat[j] = (feat[j] - mean[j]) / std[j];
        }
        float logits[2] = {b[0], b[1]};
        for (int j = 0; j < 16; j++) {
            float f = feat[j];
            logits[0] += f * W[j * 2 + 0];
            logits[1] += f * W[j * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```