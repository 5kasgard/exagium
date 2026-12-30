```hypothesis
Family: label-stat. Extract 10 statistical features per 64-byte window (mean, std, range, max|Δ1|, mean|Δ1|, max|Δ2|, lag-1 autocorrelation, skewness, kurtosis, high-frequency energy) and train a logistic regression. These features directly capture the injected anomalies (spike → max|Δ1|, level shift → max|Δ2|, frequency change → autocorrelation, HF energy) and are far fewer than the 64 per-byte features of label-linear, so inference should be faster. If dev accuracy does not exceed label-linear, the features are insufficient or the linear model is too weak.
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameters (fixed, chosen a priori)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8 array of length 64
    xf = x.astype(np.float32)
    n = len(xf)
    mean = xf.mean()
    std = xf.std()
    rng = xf.max() - xf.min()
    diff1 = np.diff(xf)
    max_abs_diff1 = np.abs(diff1).max()
    mean_abs_diff1 = np.abs(diff1).mean()
    diff2 = np.diff(diff1)
    max_abs_diff2 = np.abs(diff2).max()
    if std > 0:
        autocorr = np.corrcoef(xf[:-1], xf[1:])[0,1]
        skew = np.mean((xf - mean)**3) / (std**3)
        kurt = np.mean((xf - mean)**4) / (std**4) - 3.0
    else:
        autocorr = 0.0
        skew = 0.0
        kurt = 0.0
    hf_energy = np.sum(diff1**2)
    return np.array([mean, std, rng, max_abs_diff1, mean_abs_diff1,
                     max_abs_diff2, autocorr, skew, kurt, hf_energy], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features for all training windows
    feats = np.stack([compute_features(X_bytes[i]) for i in range(n)])
    d_feat = feats.shape[1]

    # standardize features using training statistics
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std

    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d_feat, C)) * math.sqrt(6.0 / d_feat)).astype(np.float32)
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights file
    magic = 0x53544154  # "STAT"
    out = struct.pack("<3i", magic, d_feat, C)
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int d_feat = hdr[1], C = hdr[2];
    if (C != 2 || d_feat != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 12 + (size_t)d_feat * 2 * 4 + (size_t)d_feat * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hdr + 3);
    const float *feat_std = feat_mean + d_feat;
    const float *W = feat_std + d_feat;
    const float *b = W + (size_t)d_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // compute features
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;

        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        var /= 64.0f;
        float std = sqrtf(var);

        float minv = xf[0], maxv = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < minv) minv = xf[j]; if (xf[j] > maxv) maxv = xf[j]; }
        float rng = maxv - minv;

        float diff1[63];
        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            diff1[j] = xf[j+1] - xf[j];
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
            sum_abs_diff1 += ad;
        }
        float mean_abs_diff1 = sum_abs_diff1 / 63.0f;

        float diff2[62];
        float max_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            diff2[j] = diff1[j+1] - diff1[j];
            float ad = fabsf(diff2[j]);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }

        float autocorr = 0.0f;
        if (std > 0.0f) {
            float cov = 0.0f;
            for (int j = 0; j < 63; j++) cov += (xf[j] - mean) * (xf[j+1] - mean);
            cov /= 63.0f;
            autocorr = cov / var;
        }

        float skew = 0.0f, kurt = 0.0f;
        if (std > 0.0f) {
            float m3 = 0.0f, m4 = 0.0f;
            for (int j = 0; j < 64; j++) {
                float d = xf[j] - mean;
                m3 += d * d * d;
                m4 += d * d * d * d;
            }
            m3 /= 64.0f; m4 /= 64.0f;
            skew = m3 / (std * std * std);
            kurt = m4 / (var * var) - 3.0f;
        }

        float hf_energy = 0.0f;
        for (int j = 0; j < 63; j++) hf_energy += diff1[j] * diff1[j];

        feat[0] = mean; feat[1] = std; feat[2] = rng;
        feat[3] = max_abs_diff1; feat[4] = mean_abs_diff1; feat[5] = max_abs_diff2;
        feat[6] = autocorr; feat[7] = skew; feat[8] = kurt; feat[9] = hf_energy;

        // normalize
        for (int f = 0; f < d_feat; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // linear logits
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < d_feat; f++) sum += feat[f] * W[(size_t)f * C + c];
            logits[c] = sum;
        }

        // argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```