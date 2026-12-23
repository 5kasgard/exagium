```hypothesis
Family: label-statlog (statistical features + logistic regression). The anomalies (spike, level shift, frequency change) manifest clearly in window-level statistics: mean/std for level shifts, max-min/max-diff for spikes, autocorrelation/differences for frequency changes. A logistic regression on ~12 hand-crafted features captures these with far fewer parameters (12*2 weights) and lower inference cost than label-linear's 64*256*2 table lookups. Failure mode: if anomaly position within the 64-sample window is critical and not captured by global/quarter statistics, accuracy drops below label-linear.
```
```python
"""label-statlog: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (12): mean, std, max-min, max|diff1|, mean|diff1|, max|diff2|, autocorr1, autocorr2,
zero-cross-rate(diff1), mean_diff_halves, std_diff_halves, max_diff_halves.
Standardized per feature on training set. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Exports: magic(0x53544C47), nfeat, nclass; float32 feat_mean[nfeat], feat_std[nfeat], W[nfeat][nclass], b[nclass]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C47  # 'STLG'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 12) float32 features"""
    n = X.shape[0]
    f = np.zeros((n, 12), dtype=np.float32)
    Xf = X.astype(np.float32)
    # 0: mean
    f[:, 0] = Xf.mean(axis=1)
    # 1: std
    f[:, 1] = Xf.std(axis=1)
    # 2: max - min
    f[:, 2] = Xf.max(axis=1) - Xf.min(axis=1)
    # first differences
    diff1 = Xf[:, 1:] - Xf[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 3: max |diff1|
    f[:, 3] = abs_diff1.max(axis=1)
    # 4: mean |diff1|
    f[:, 4] = abs_diff1.mean(axis=1)
    # second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 5: max |diff2|
    f[:, 5] = abs_diff2.max(axis=1)
    # 6: autocorr lag 1
    x = Xf - f[:, 0:1]
    num1 = (x[:, :-1] * x[:, 1:]).sum(axis=1)
    den = (x * x).sum(axis=1) + 1e-8
    f[:, 6] = num1 / den
    # 7: autocorr lag 2
    num2 = (x[:, :-2] * x[:, 2:]).sum(axis=1)
    f[:, 7] = num2 / den
    # 8: zero crossing rate of diff1
    sign_changes = ((diff1[:, :-1] * diff1[:, 1:]) < 0).sum(axis=1)
    f[:, 8] = sign_changes / 62.0
    # 9: mean first half - mean second half
    half = 32
    f[:, 9] = Xf[:, :half].mean(axis=1) - Xf[:, half:].mean(axis=1)
    # 10: std first half - std second half
    f[:, 10] = Xf[:, :half].std(axis=1) - Xf[:, half:].std(axis=1)
    # 11: max first half - max second half
    f[:, 11] = Xf[:, :half].max(axis=1) - Xf[:, half:].max(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)
    n, nfeat = F.shape

    # Standardize features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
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
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, nfeat, nclass, feat_mean, feat_std, W, b
    out = struct.pack("<3i", MAGIC, nfeat, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statlog inference: ./infer weights.bin in.rec N
 * Computes 12 statistical features from 64-byte window, standardizes, linear classification. */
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
    float *hd = (float *)slurp(argv[1], &nw);
    if (nw < 12 || ((int32_t *)hd)[0] != 0x53544C47) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hdi = (int32_t *)hd;
    int nfeat = hdi[1], C = hdi[2];
    if (C != 2 || nfeat != 12) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 12 + (long)nfeat * C + C;  // 3 ints + feat_mean[12] + feat_std[12] + W[12*2] + b[2]
    if (nw != 12 + expected * 4) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, 12 + expected * 4); return 3; }

    const float *feat_mean = hd + 3;
    const float *feat_std = feat_mean + 12;
    const float *W = feat_std + 12;
    const float *b = W + 24;  // 12 * 2

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], z[12], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        // Feature 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        // Feature 2: max - min
        float xmin = xf[0], xmax = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < xmin) xmin = xf[j]; if (xf[j] > xmax) xmax = xf[j]; }
        feat[2] = xmax - xmin;

        // First differences
        float diff1[63], abs_diff1[63];
        for (int j = 0; j < 63; j++) { diff1[j] = xf[j+1] - xf[j]; abs_diff1[j] = fabsf(diff1[j]); }

        // Feature 3: max |diff1|
        feat[3] = abs_diff1[0];
        for (int j = 1; j < 63; j++) if (abs_diff1[j] > feat[3]) feat[3] = abs_diff1[j];

        // Feature 4: mean |diff1|
        float sum_abs1 = 0.0f;
        for (int j = 0; j < 63; j++) sum_abs1 += abs_diff1[j];
        feat[4] = sum_abs1 / 63.0f;

        // Second differences
        float diff2[62], abs_diff2[62];
        for (int j = 0; j < 62; j++) { diff2[j] = diff1[j+1] - diff1[j]; abs_diff2[j] = fabsf(diff2[j]); }

        // Feature 5: max |diff2|
        feat[5] = abs_diff2[0];
        for (int j = 1; j < 62; j++) if (abs_diff2[j] > feat[5]) feat[5] = abs_diff2[j];

        // Centered signal for autocorr
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - feat[0];
        float den = 0.0f;
        for (int j = 0; j < 64; j++) den += xc[j] * xc[j];
        den += 1e-8f;

        // Feature 6: autocorr lag 1
        float num1 = 0.0f;
        for (int j = 0; j < 63; j++) num1 += xc[j] * xc[j+1];
        feat[6] = num1 / den;

        // Feature 7: autocorr lag 2
        float num2 = 0.0f;
        for (int j = 0; j < 62; j++) num2 += xc[j] * xc[j+2];
        feat[7] = num2 / den;

        // Feature 8: zero crossing rate of diff1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff1[j] * diff1[j+1] < 0.0f) zc++;
        feat[8] = (float)zc / 62.0f;

        // Features 9-11: half-window statistics
        float sum_h1 = 0.0f, sum_h2 = 0.0f, max_h1 = xf[0], max_h2 = xf[32];
        for (int j = 0; j < 32; j++) { sum_h1 += xf[j]; if (xf[j] > max_h1) max_h1 = xf[j]; }
        for (int j = 32; j < 64; j++) { sum_h2 += xf[j]; if (xf[j] > max_h2) max_h2 = xf[j]; }
        float mean_h1 = sum_h1 / 32.0f, mean_h2 = sum_h2 / 32.0f;
        feat[9] = mean_h1 - mean_h2;

        float var_h1 = 0.0f, var_h2 = 0.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - mean_h1; var_h1 += d * d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - mean_h2; var_h2 += d * d; }
        feat[10] = sqrtf(var_h1 / 32.0f) - sqrtf(var_h2 / 32.0f);

        feat[11] = max_h1 - max_h2;

        // Standardize and classify
        for (int f = 0; f < 12; f++) z[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 12; f++) {
            scores[0] += z[f] * W[f * 2 + 0];
            scores[1] += z[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```