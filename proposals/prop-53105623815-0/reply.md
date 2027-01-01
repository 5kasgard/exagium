```hypothesis
The featstat family computes 16 handcrafted statistical features from each 64-byte window (mean, std, min, max, first/second difference moments, zero crossings, range, total variation, autocorrelations at lags 1–2, and high-frequency energy) and trains a logistic regression on them. These features are designed to capture the injected anomalies (spikes, level shifts, frequency changes) better than a per-byte linear model while using far fewer parameters (16 vs 16384), so inference should be much cheaper. If the features are insufficiently discriminative, dev accuracy will not exceed label-linear.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16  # number of features
C = 2   # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(rec):
    """rec: bytes of length 64. Returns list of 16 float32 features."""
    x = [b for b in rec]
    n = 64
    # 1 mean
    mean = sum(x) / n
    # 2 std
    var = sum((xi - mean) ** 2 for xi in x) / n
    std = math.sqrt(var) if var > 0 else 0.0
    # 3 min, 4 max
    xmin = min(x)
    xmax = max(x)
    # first differences
    diff1 = [x[i+1] - x[i] for i in range(n-1)]
    n1 = n - 1
    mean_d1 = sum(diff1) / n1
    var_d1 = sum((d - mean_d1) ** 2 for d in diff1) / n1
    std_d1 = math.sqrt(var_d1) if var_d1 > 0 else 0.0
    max_d1 = max(diff1)
    min_d1 = min(diff1)
    # second differences
    diff2 = [diff1[i+1] - diff1[i] for i in range(n1-1)]
    n2 = n1 - 1
    mean_d2 = sum(diff2) / n2 if n2 > 0 else 0.0
    var_d2 = sum((d - mean_d2) ** 2 for d in diff2) / n2 if n2 > 0 else 0.0
    std_d2 = math.sqrt(var_d2) if var_d2 > 0 else 0.0
    # zero crossings
    zc = 0
    for i in range(n-1):
        if (x[i] - mean) * (x[i+1] - mean) < 0:
            zc += 1
    # range
    r = xmax - xmin
    # total variation
    tv = sum(abs(d) for d in diff1)
    # autocorrelation lag 1
    acf1_num = sum((x[i] - mean) * (x[i+1] - mean) for i in range(n-1))
    acf1_den = sum((xi - mean) ** 2 for xi in x)
    acf1 = acf1_num / acf1_den if acf1_den != 0 else 0.0
    # autocorrelation lag 2
    acf2_num = sum((x[i] - mean) * (x[i+2] - mean) for i in range(n-2))
    acf2 = acf2_num / acf1_den if acf1_den != 0 else 0.0
    # high frequency energy (mean square of second differences)
    hf = sum(d * d for d in diff2) / n2 if n2 > 0 else 0.0

    feats = [mean, std, float(xmin), float(xmax), mean_d1, std_d1, float(max_d1), float(min_d1),
             mean_d2, std_d2, float(zc), float(r), float(tv), acf1, acf2, hf]
    return [float(f) for f in feats]

def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X_raw = train_in
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    n = len(X_raw)
    # compute features
    X_feats = np.zeros((n, F), dtype=np.float32)
    for i, rec in enumerate(X_raw):
        X_feats[i] = compute_features(rec)
    # normalize per feature
    feat_means = X_feats.mean(axis=0)
    feat_stds = X_feats.std(axis=0)
    feat_stds[feat_stds == 0] = 1.0
    X = (X_feats - feat_means) / feat_stds
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = X[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)  # (batch, C)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # write weights.bin
    magic = 0x46454154  # "FEAT" little-endian
    out = struct.pack("<3I", magic, F, C)
    out += feat_means.astype("<f4").tobytes()
    out += feat_stds.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void compute_features(const unsigned char *rec, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)rec[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d*d; }
    var /= 64.0f;
    float std = var > 0.0f ? sqrtf(var) : 0.0f;
    float xmin = x[0], xmax = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < xmin) xmin = x[i]; if (x[i] > xmax) xmax = x[i]; }
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    float mean_d1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_d1 += diff1[i];
    mean_d1 /= 63.0f;
    float var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = diff1[i] - mean_d1; var_d1 += d*d; }
    var_d1 /= 63.0f;
    float std_d1 = var_d1 > 0.0f ? sqrtf(var_d1) : 0.0f;
    float max_d1 = diff1[0], min_d1 = diff1[0];
    for (int i = 1; i < 63; i++) { if (diff1[i] > max_d1) max_d1 = diff1[i]; if (diff1[i] < min_d1) min_d1 = diff1[i]; }
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];
    float mean_d2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_d2 += diff2[i];
    mean_d2 /= 62.0f;
    float var_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = diff2[i] - mean_d2; var_d2 += d*d; }
    var_d2 /= 62.0f;
    float std_d2 = var_d2 > 0.0f ? sqrtf(var_d2) : 0.0f;
    int zc = 0;
    for (int i = 0; i < 63; i++) if ((x[i] - mean) * (x[i+1] - mean) < 0.0f) zc++;
    float range = xmax - xmin;
    float tv = 0.0f;
    for (int i = 0; i < 63; i++) tv += fabsf(diff1[i]);
    float acf1_num = 0.0f, acf_den = 0.0f;
    for (int i = 0; i < 63; i++) acf1_num += (x[i] - mean) * (x[i+1] - mean);
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; acf_den += d*d; }
    float acf1 = acf_den != 0.0f ? acf1_num / acf_den : 0.0f;
    float acf2_num = 0.0f;
    for (int i = 0; i < 62; i++) acf2_num += (x[i] - mean) * (x[i+2] - mean);
    float acf2 = acf_den != 0.0f ? acf2_num / acf_den : 0.0f;
    float hf = 0.0f;
    for (int i = 0; i < 62; i++) hf += diff2[i] * diff2[i];
    hf /= 62.0f;

    feats[0] = mean; feats[1] = std; feats[2] = xmin; feats[3] = xmax;
    feats[4] = mean_d1; feats[5] = std_d1; feats[6] = max_d1; feats[7] = min_d1;
    feats[8] = mean_d2; feats[9] = std_d2; feats[10] = (float)zc; feats[11] = range;
    feats[12] = tv; feats[13] = acf1; feats[14] = acf2; feats[15] = hf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 16 || C != 2) { fprintf(stderr, "unexpected F or C\n"); return 3; }
    size_t expected = 12 + 8*F + 4*F*C + 4*C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *feat_means = (float *)(hdr + 3);
    float *feat_stds = feat_means + F;
    float *W = feat_stds + F;
    float *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16], norm_feats[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int f = 0; f < F; f++) norm_feats[f] = (feats[f] - feat_means[f]) / feat_stds[f];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) sum += norm_feats[f] * W[f * C + c];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```