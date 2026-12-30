```hypothesis
Family: feat-statlog (statistical features + logistic regression). The 64-byte windows are quantized noisy sinusoids with three anomaly types: spike (local), level shift (global mean change), frequency change (spectral). Label-linear uses per-byte z-scores but ignores temporal structure. This extracts 14 handcrafted features (mean, std, max adjacent diff, half-window mean/var diff, 5 autocorrelations, skewness, kurtosis, min/max) that directly target the anomaly signatures, then learns a 14→2 logistic regression. Expects >0.98 dev accuracy at ~3000 instructions/item. Fails if accuracy <0.97 (features insufficient) or instructions >8000 (feature computation too heavy).
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 14), dtype=np.float32)
    mean = Xf.mean(axis=1)
    feats[:, 0] = mean
    Xc = Xf - mean[:, None]
    m2 = (Xc * Xc).mean(axis=1)
    feats[:, 1] = np.sqrt(m2 + 1e-8)
    diff = np.abs(Xf[:, 1:] - Xf[:, :-1])
    feats[:, 2] = diff.max(axis=1)
    first = Xf[:, :32]
    second = Xf[:, 32:]
    mean_first = first.mean(axis=1)
    mean_second = second.mean(axis=1)
    feats[:, 3] = mean_second - mean_first
    var_first = ((first - mean_first[:, None])**2).mean(axis=1)
    var_second = ((second - mean_second[:, None])**2).mean(axis=1)
    feats[:, 4] = var_second - var_first
    lags = [1, 2, 4, 8, 16]
    for idx, lag in enumerate(lags):
        prod = (Xc[:, :-lag] * Xc[:, lag:]).mean(axis=1)
        feats[:, 5 + idx] = prod / (m2 + 1e-8)
    m3 = (Xc ** 3).mean(axis=1)
    m4 = (Xc ** 4).mean(axis=1)
    std = feats[:, 1]
    feats[:, 10] = m3 / (std**3 + 1e-8)
    feats[:, 11] = m4 / (std**4 + 1e-8) - 3.0
    feats[:, 12] = Xf.max(axis=1)
    feats[:, 13] = Xf.min(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64
    F = extract_features(X)
    n, nfeat = F.shape
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    magic = 0x414E4F46
    out = struct.pack("<3i", magic, nfeat, C)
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (C != 2 || nfeat != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * nfeat * 2 + 4L * nfeat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + nfeat;
    const float *W = feat_std + nfeat;
    const float *b = W + (long)nfeat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[14], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        float m2 = 0.0f, m3 = 0.0f, m4 = 0.0f, max_diff = 0.0f;
        float max_val = xf[0], min_val = xf[0];
        for (int j = 0; j < 64; j++) {
            float xc = xf[j] - mean;
            float xc2 = xc * xc;
            m2 += xc2; m3 += xc2 * xc; m4 += xc2 * xc2;
            if (j < 63) { float d = fabsf(xf[j+1] - xf[j]); if (d > max_diff) max_diff = d; }
            if (xf[j] > max_val) max_val = xf[j];
            if (xf[j] < min_val) min_val = xf[j];
        }
        m2 /= 64.0f; m3 /= 64.0f; m4 /= 64.0f;
        float std = sqrtf(m2 + 1e-8f);
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        float mean_first = sum_first / 32.0f, mean_second = sum_second / 32.0f;
        float var_first = 0.0f, var_second = 0.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - mean_first; var_first += d * d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - mean_second; var_second += d * d; }
        var_first /= 32.0f; var_second /= 32.0f;
        float autocorr[5]; int lags[5] = {1, 2, 4, 8, 16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li]; float prod_sum = 0.0f;
            for (int j = 0; j < 64 - lag; j++) prod_sum += (xf[j] - mean) * (xf[j+lag] - mean);
            autocorr[li] = prod_sum / ((64 - lag) * (m2 + 1e-8f));
        }
        float skewness = m3 / (std * std * std + 1e-8f);
        float kurtosis = m4 / (std * std * std * std + 1e-8f) - 3.0f;
        features[0] = mean; features[1] = std; features[2] = max_diff;
        features[3] = mean_second - mean_first; features[4] = var_second - var_first;
        features[5] = autocorr[0]; features[6] = autocorr[1]; features[7] = autocorr[2];
        features[8] = autocorr[3]; features[9] = autocorr[4];
        features[10] = skewness; features[11] = kurtosis;
        features[12] = max_val; features[13] = min_val;
        for (int c = 0; c < 2; c++) scores[c] = b[c];
        for (int f = 0; f < 14; f++) {
            float z = (features[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < 2; c++) scores[c] += z * W[(long)f * 2 + c];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```