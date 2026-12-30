```hypothesis
Family: feat-anom (engineered features + logistic regression). The anomaly types (spike, level shift, frequency change) in noisy sinusoids produce distinct signatures in time-domain statistics: spikes increase high-order moments and max differences; level shifts change the mean; frequency changes alter zero-crossing rate and autocorrelation. A small set of 12 robust features (mean, variance, max/mean absolute 1st/2nd differences, outlier counts, zero-crossings, autocorr at lags 1-2, skewness, kurtosis) captures these. Logistic regression on z-scored features is fast to train, deterministic, and yields a tiny inference model (216 bytes). If dev accuracy is below ~0.97, the features are insufficient and a learned representation (CNN/MLP) is needed.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'MONA' little-endian
NFEAT, NCLASSES = 12, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 12) float32 features."""
    n = X_bytes.shape[0]
    x = X_bytes.astype(np.float32)  # 0..255
    feats = np.zeros((n, NFEAT), np.float32)

    # 0: mean
    mean = x.mean(axis=1)
    feats[:, 0] = mean

    # 1: variance
    var = x.var(axis=1)
    feats[:, 1] = var

    # first differences
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 2: max absolute first difference
    feats[:, 2] = abs_diff1.max(axis=1)
    # 3: mean absolute first difference
    feats[:, 3] = abs_diff1.mean(axis=1)

    # second differences
    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 4: max absolute second difference
    feats[:, 4] = abs_diff2.max(axis=1)

    # 5,6: outlier counts (beyond mean ± 3*std)
    std = np.sqrt(var + 1e-8)
    high_thresh = mean + 3 * std
    low_thresh = mean - 3 * std
    feats[:, 5] = np.sum(x > high_thresh[:, None], axis=1)
    feats[:, 6] = np.sum(x < low_thresh[:, None], axis=1)

    # 7: zero-crossing rate of (x - mean)
    centered = x - mean[:, None]
    signs = np.sign(centered)
    # ignore zeros by treating as previous sign? simple: sign(0)=0, crossing when sign changes and neither is 0
    # simpler: count sign changes in centered
    zc = np.sum((centered[:, :-1] * centered[:, 1:]) < 0, axis=1)
    feats[:, 7] = zc

    # 8,9: autocorrelation at lag 1 and 2
    # autocorr = sum((x_i - mu)(x_{i+lag} - mu)) / sum((x_i - mu)^2)
    denom = np.sum(centered * centered, axis=1) + 1e-8
    ac1 = np.sum(centered[:, :-1] * centered[:, 1:], axis=1) / denom
    ac2 = np.sum(centered[:, :-2] * centered[:, 2:], axis=1) / denom
    feats[:, 8] = ac1
    feats[:, 9] = ac2

    # 10: skewness
    m3 = np.mean(centered ** 3, axis=1)
    feats[:, 10] = m3 / (std ** 3 + 1e-8)

    # 11: excess kurtosis
    m4 = np.mean(centered ** 4, axis=1)
    feats[:, 11] = m4 / (var ** 2 + 1e-8) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == NCLASSES
    assert X_bytes.shape[1] == 64

    rng = np.random.default_rng(SEED)

    # Extract features
    Z = extract_features(X_bytes)  # (n, 12)
    n, d = Z.shape
    assert d == NFEAT

    # Z-score normalization on training set
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std < 1e-8] = 1.0
    Z_norm = (Z - feat_mean) / feat_std

    # Logistic regression (2-class softmax) with Adam
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_batch, y_batch = Z_norm[idx], y[idx]
            logits = z_batch @ W + b
            g = softmax_grad(logits, y_batch)
            grad_W = z_batch.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Layout: magic(4), nfeat(4), nclass(4), feat_mean[12], feat_std[12], W[12*2], b[2] all float32 little-endian
    out = struct.pack("<3i", MAGIC, NFEAT, NCLASSES)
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 12 || nclass != 2) { fprintf(stderr, "bad weights: dims %d %d\n", nfeat, nclass); return 3; }
    size_t expected = 16 + (size_t)nfeat * 4 * 2 + (size_t)nfeat * nclass * 4 + (size_t)nclass * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld != %zu\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + nfeat;
    const float *W = feat_std + nfeat;
    const float *b = W + (size_t)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], znorm[12], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        feat[0] = mean;

        // 1: variance
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        var /= 64.0f;
        feat[1] = var;
        float std = sqrtf(var + 1e-8f);

        // first differences
        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(xf[j+1] - xf[j]);
            sum_abs_diff1 += d;
            if (d > max_abs_diff1) max_abs_diff1 = d;
        }
        feat[2] = max_abs_diff1;
        feat[3] = sum_abs_diff1 / 63.0f;

        // second differences
        float max_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(xf[j+2] - 2.0f * xf[j+1] + xf[j]);
            if (d > max_abs_diff2) max_abs_diff2 = d;
        }
        feat[4] = max_abs_diff2;

        // outlier counts
        float high_thresh = mean + 3.0f * std;
        float low_thresh = mean - 3.0f * std;
        int cnt_high = 0, cnt_low = 0;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > high_thresh) cnt_high++;
            if (xf[j] < low_thresh) cnt_low++;
        }
        feat[5] = (float)cnt_high;
        feat[6] = (float)cnt_low;

        // zero-crossing rate of centered signal
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float c1 = xf[j] - mean;
            float c2 = xf[j+1] - mean;
            if (c1 * c2 < 0.0f) zc++;
        }
        feat[7] = (float)zc;

        // autocorrelation lag 1 and 2
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) { float c = xf[j] - mean; denom += c * c; }
        denom += 1e-8f;
        float num1 = 0.0f, num2 = 0.0f;
        for (int j = 0; j < 63; j++) num1 += (xf[j] - mean) * (xf[j+1] - mean);
        for (int j = 0; j < 62; j++) num2 += (xf[j] - mean) * (xf[j+2] - mean);
        feat[8] = num1 / denom;
        feat[9] = num2 / denom;

        // skewness
        float m3 = 0.0f;
        for (int j = 0; j < 64; j++) { float c = xf[j] - mean; m3 += c * c * c; }
        m3 /= 64.0f;
        feat[10] = m3 / (std * std * std + 1e-8f);

        // excess kurtosis
        float m4 = 0.0f;
        for (int j = 0; j < 64; j++) { float c = xf[j] - mean; m4 += c * c * c * c; }
        m4 /= 64.0f;
        feat[11] = m4 / (var * var + 1e-8f) - 3.0f;

        // Normalize
        for (int f = 0; f < 12; f++) znorm[f] = (feat[f] - feat_mean[f]) / feat_std[f];

        // Linear layer
        logits[0] = b[0]; logits[1] = b[1];
        for (int f = 0; f < 12; f++) {
            logits[0] += znorm[f] * W[f * 2 + 0];
            logits[1] += znorm[f] * W[f * 2 + 1];
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```