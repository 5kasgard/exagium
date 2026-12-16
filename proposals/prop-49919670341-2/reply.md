```hypothesis
Family: label-stat — statistical feature extractor + logistic regression.
Why: Anomalies (spikes, level shifts, frequency changes) in 64-sample quantized sinusoids manifest strongly in moment, difference, and autocorrelation statistics. A linear model on 12 handcrafted features captures these temporal patterns with far fewer parameters and lower inference cost than per-byte linear models.
Failure signal: Dev accuracy ≤ label-linear baseline, or inference cost (instructions/item) not substantially lower.
```
```python
"""label-stat: statistical features + logistic regression for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic(0x53544154), nfeat, nclass; float32 feat_mean[nfeat], feat_std[nfeat], W[nfeat*nclass], b[nclass]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
NFEAT = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.empty((n, NFEAT), dtype=np.float32)

    # 0: mean, 1: std, 2: min, 3: max, 4: range
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = feats[:, 3] - feats[:, 2]

    # first differences
    diff1 = np.diff(x, axis=1)  # (n, 63)
    feats[:, 5] = np.abs(diff1).mean(axis=1)          # mean abs diff
    feats[:, 6] = np.abs(diff1).max(axis=1)           # max abs diff (spike)

    # second differences
    diff2 = np.diff(diff1, axis=1)  # (n, 62)
    feats[:, 7] = np.abs(diff2).mean(axis=1)          # mean abs 2nd diff

    # autocorrelation lag 1 and 2
    xc = x - x.mean(axis=1, keepdims=True)
    var = (xc * xc).mean(axis=1) + 1e-8
    feats[:, 8] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (var * 63)   # lag 1
    feats[:, 9] = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / (var * 62)   # lag 2

    # zero-crossing rate of first diff
    sign = np.sign(diff1)
    zc = ((sign[:, :-1] * sign[:, 1:]) < 0).sum(axis=1)
    feats[:, 10] = zc / 62.0

    # outlier count (|x-mean| > 3*std)
    std = np.sqrt(var)
    outliers = np.sum(np.abs(xc) > 3 * std[:, None], axis=1)
    feats[:, 11] = outliers

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X).astype(np.float32)
    n, d = Z.shape
    assert d == NFEAT

    # Normalize features
    fmean = Z.mean(axis=0)
    fstd = Z.std(axis=0) + 1e-8
    Z = (Z - fmean) / fstd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gradW = z.T @ grad + L2 * W
            gradb = grad.sum(axis=0)
            grads = [gradW, gradb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes 12 statistical features per 64-byte window, normalizes, linear layer, argmax. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 12 || nclass != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (2 * nfeat + nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 3);
    const float *fstd  = fmean + nfeat;
    const float *W     = fstd  + nfeat;
    const float *b     = W     + nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Single-pass feature computation
        float sum = 0, sum2 = 0;
        float vmin = 255, vmax = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        if (var < 0) var = 0;
        float std = sqrtf(var + 1e-8f);
        float range = vmax - vmin;

        // First diff stats
        float diff_abs_sum = 0, diff_abs_max = 0;
        float prev = xi[0];
        float prev_d = 0;
        int zero_cross = 0;
        for (int j = 1; j < 64; j++) {
            float v = xi[j];
            float d = v - prev;
            float ad = fabsf(d);
            diff_abs_sum += ad;
            if (ad > diff_abs_max) diff_abs_max = ad;
            if (j > 1) {
                if ((d > 0 && prev_d < 0) || (d < 0 && prev_d > 0)) zero_cross++;
            }
            prev_d = d;
            prev = v;
        }
        float mean_abs_diff = diff_abs_sum / 63.0f;

        // Second diff stats
        float diff2_abs_sum = 0;
        prev = xi[0];
        prev_d = xi[1] - xi[0];
        for (int j = 2; j < 64; j++) {
            float v = xi[j];
            float d = v - prev;
            float d2 = d - prev_d;
            diff2_abs_sum += fabsf(d2);
            prev_d = d;
            prev = v;
        }
        float mean_abs_diff2 = diff2_abs_sum / 62.0f;

        // Autocorr lag 1, 2
        float ac1_num = 0, ac2_num = 0;
        for (int j = 0; j < 63; j++) ac1_num += (xi[j] - mean) * (xi[j + 1] - mean);
        for (int j = 0; j < 62; j++) ac2_num += (xi[j] - mean) * (xi[j + 2] - mean);
        float ac1 = ac1_num / (var * 63.0f + 1e-8f);
        float ac2 = ac2_num / (var * 62.0f + 1e-8f);

        // Zero-crossing rate
        float zcr = zero_cross / 62.0f;

        // Outlier count
        int outliers = 0;
        float thr = 3.0f * std;
        for (int j = 0; j < 64; j++) if (fabsf(xi[j] - mean) > thr) outliers++;

        // Assemble feature vector
        feat[0] = mean;
        feat[1] = std;
        feat[2] = vmin;
        feat[3] = vmax;
        feat[4] = range;
        feat[5] = mean_abs_diff;
        feat[6] = diff_abs_max;
        feat[7] = mean_abs_diff2;
        feat[8] = ac1;
        feat[9] = ac2;
        feat[10] = zcr;
        feat[11] = (float)outliers;

        // Normalize and linear layer
        for (int c = 0; c < nclass; c++) score[c] = b[c];
        for (int j = 0; j < nfeat; j++) {
            float z = (feat[j] - fmean[j]) / fstd[j];
            for (int c = 0; c < nclass; c++) score[c] += z * W[j * nclass + c];
        }
        unsigned char best = score[1] > score[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```