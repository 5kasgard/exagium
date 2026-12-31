```hypothesis
Family: label-feat8. Compute 8 handcrafted statistical features per 64-sample window (mean, std, min, max, max abs diff, mean abs diff, zero crossings, peak-to-peak) and train a logistic regression. These features directly capture the three anomaly types: spikes increase max abs diff, level shifts change mean, frequency changes affect zero crossings. A linear model on these features should exceed label-linear accuracy because label-linear treats each position independently and misses temporal structure. If the features are insufficient to separate the classes, dev accuracy will not beat label-linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 8
MAGIC = 0x46454154  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(bytes64):
    # dequantize: byte -> float approx in [-4,4]
    x = (bytes64.astype(np.float32) / 255.0) * 8.0 - 4.0
    # features
    mean = x.mean()
    std = x.std()
    mn = x.min()
    mx = x.max()
    diff = x[1:] - x[:-1]
    max_abs_diff = np.abs(diff).max()
    mean_abs_diff = np.abs(diff).mean()
    # zero crossings
    zero_cross = ((x[:-1] * x[1:]) < 0).sum()
    peak_to_peak = mx - mn
    return np.array([mean, std, mn, mx, max_abs_diff, mean_abs_diff, zero_cross, peak_to_peak], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # compute features for all training samples
    X_feat = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_bytes[i])
    # normalize using training set statistics
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (X_feat - feat_mean) / feat_std
    # train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # write weights.bin
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 8 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize and compute features in one pass
        float sum = 0.0f, sum2 = 0.0f;
        float mn = 1e9f, mx = -1e9f;
        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
        int zero_cross = 0;
        float prev = (xi[0] / 255.0f) * 8.0f - 4.0f;
        sum += prev; sum2 += prev * prev;
        if (prev < mn) mn = prev;
        if (prev > mx) mx = prev;
        for (int j = 1; j < 64; j++) {
            float cur = (xi[j] / 255.0f) * 8.0f - 4.0f;
            sum += cur; sum2 += cur * cur;
            if (cur < mn) mn = cur;
            if (cur > mx) mx = cur;
            float diff = cur - prev;
            float adiff = diff >= 0 ? diff : -diff;
            if (adiff > max_abs_diff) max_abs_diff = adiff;
            sum_abs_diff += adiff;
            if (prev * cur < 0) zero_cross++;
            prev = cur;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 1.0f;
        feat[0] = (mean - feat_mean[0]) / feat_std[0];
        feat[1] = (std - feat_mean[1]) / feat_std[1];
        feat[2] = (mn - feat_mean[2]) / feat_std[2];
        feat[3] = (mx - feat_mean[3]) / feat_std[3];
        feat[4] = (max_abs_diff - feat_mean[4]) / feat_std[4];
        feat[5] = ((sum_abs_diff / 63.0f) - feat_mean[5]) / feat_std[5];
        feat[6] = ((float)zero_cross - feat_mean[6]) / feat_std[6];
        feat[7] = ((mx - mn) - feat_mean[7]) / feat_std[7];
        // linear classification
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < n_feat; f++) s += feat[f] * W[f * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```