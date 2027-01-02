```hypothesis
Family: featstat (statistical feature extractor + logistic regression).
Why: Anomalies in sinusoids (spikes, level shifts, frequency changes) manifest in global statistics: mean/shift, variance/spike, autocorrelation/frequency, zero-crossings/frequency, difference extremes/spikes. A small set of 14 hand-crafted features captures these; logistic regression on normalized features is fast, deterministic, and has few parameters (14×2 weights). Beats label-linear by using signal-aware features instead of per-byte tables.
Failure signal: Dev accuracy ≤ label-linear (0.9695) or instructions/item > 50k.
```
```python
"""featstat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (14): mean, std, min, max, range, mean|diff1|, std|diff1|, max|diff1|,
autocorr lag1, lag2, lag4, zero-crossings, mean|diff2|, std|diff2|.
Logistic regression (2 classes) with Adam, L2, fixed seed. Exports feature
norm params and classifier weights. Format: magic 0x46535441, nF=14, C=2,
feat_mean[14], feat_std[14], W[14][2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46535441  # "FSTA"
N_FEAT = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 14) float32 features."""
    # map bytes 0..255 back to approx [-4, 4]: (b/255)*8 - 4
    xf = X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0  # (n, 64)
    n = xf.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # 0: mean, 1: std, 2: min, 3: max, 4: range
    feats[:, 0] = xf.mean(axis=1)
    feats[:, 1] = xf.std(axis=1)
    feats[:, 2] = xf.min(axis=1)
    feats[:, 3] = xf.max(axis=1)
    feats[:, 4] = feats[:, 3] - feats[:, 2]

    # first differences
    d1 = xf[:, 1:] - xf[:, :-1]  # (n, 63)
    ad1 = np.abs(d1)
    # 5: mean|d1|, 6: std|d1|, 7: max|d1|
    feats[:, 5] = ad1.mean(axis=1)
    feats[:, 6] = ad1.std(axis=1)
    feats[:, 7] = ad1.max(axis=1)

    # autocorrelation at lags 1, 2, 4 -> 8,9,10
    for idx, lag in enumerate((1, 2, 4)):
        a = xf[:, :-lag]
        b = xf[:, lag:]
        ma = a.mean(axis=1, keepdims=True)
        mb = b.mean(axis=1, keepdims=True)
        sa = a.std(axis=1)
        sb = b.std(axis=1)
        cov = ((a - ma) * (b - mb)).mean(axis=1)
        feats[:, 8 + idx] = cov / (sa * sb + 1e-8)

    # 11: zero crossings of centered signal
    centered = xf - xf.mean(axis=1, keepdims=True)
    # sign, treating 0 as positive
    sgn = np.where(centered >= 0, 1, -1)
    zc = (sgn[:, 1:] != sgn[:, :-1]).sum(axis=1)
    feats[:, 11] = zc.astype(np.float32)

    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    ad2 = np.abs(d2)
    # 12: mean|d2|, 13: std|d2|
    feats[:, 12] = ad2.mean(axis=1)
    feats[:, 13] = ad2.std(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = extract_features(X_bytes)  # (n, 14)
    # normalize features per dimension on training set
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((Z - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    # logistic regression: W (14,2), b (2,)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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

    # pack weights: magic, nF, C, f_mean[14], f_std[14], W[14*2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* featstat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1).
 * Weights format: magic 0x46535441, nF=14, C=2,
 *   f_mean[14], f_std[14], W[14][2], b[2] (float32 LE). */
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
    if (nw < 12 || hd[0] != 0x46535441 || hd[1] != 14 || hd[2] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int nF = hd[1], C = hd[2];
    long expected = 12L + 4L * (2 * nF + nF * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + nF;
    const float *W      = f_std + nF;
    const float *b      = W + (long)nF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert bytes to float [-4,4] */
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        /* 0: mean, 1: std, 2: min, 3: max, 4: range */
        float sum = 0, sum_sq = 0, fmin = f[0], fmax = f[0];
        for (int j = 0; j < 64; j++) {
            float v = f[j];
            sum += v; sum_sq += v * v;
            if (v < fmin) fmin = v;
            if (v > fmax) fmax = v;
        }
        float mean = sum / 64.0f;
        float var = sum_sq / 64.0f - mean * mean;
        float std = var > 0 ? sqrtf(var) : 0.0f;
        feat[0] = mean; feat[1] = std; feat[2] = fmin; feat[3] = fmax; feat[4] = fmax - fmin;

        /* first differences: 5: mean|d1|, 6: std|d1|, 7: max|d1| */
        float d1[63], ad1_sum = 0, ad1_sq = 0, ad1_max = 0;
        for (int j = 0; j < 63; j++) {
            float d = f[j+1] - f[j];
            d1[j] = d;
            float ad = fabsf(d);
            ad1_sum += ad; ad1_sq += ad * ad;
            if (ad > ad1_max) ad1_max = ad;
        }
        float ad1_mean = ad1_sum / 63.0f;
        float ad1_var = ad1_sq / 63.0f - ad1_mean * ad1_mean;
        feat[5] = ad1_mean;
        feat[6] = ad1_var > 0 ? sqrtf(ad1_var) : 0.0f;
        feat[7] = ad1_max;

        /* autocorr at lags 1,2,4 -> 8,9,10 */
        for (int li = 0; li < 3; li++) {
            int lag = (li == 0) ? 1 : (li == 1 ? 2 : 4);
            int m = 64 - lag;
            float sum_a = 0, sum_b = 0, sum_aa = 0, sum_bb = 0, sum_ab = 0;
            for (int j = 0; j < m; j++) {
                float a = f[j], b = f[j+lag];
                sum_a += a; sum_b += b;
                sum_aa += a*a; sum_bb += b*b;
                sum_ab += a*b;
            }
            float ma = sum_a / m, mb = sum_b / m;
            float cov = sum_ab / m - ma * mb;
            float va = sum_aa / m - ma * ma;
            float vb = sum_bb / m - mb * mb;
            float denom = sqrtf(va * vb + 1e-8f);
            feat[8 + li] = cov / denom;
        }

        /* 11: zero crossings of centered signal */
        int zc = 0;
        float prev_sign = (f[0] - mean >= 0) ? 1.0f : -1.0f;
        for (int j = 1; j < 64; j++) {
            float cur_sign = (f[j] - mean >= 0) ? 1.0f : -1.0f;
            if (cur_sign != prev_sign) zc++;
            prev_sign = cur_sign;
        }
        feat[11] = (float)zc;

        /* second differences: 12: mean|d2|, 13: std|d2| */
        float ad2_sum = 0, ad2_sq = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = d1[j+1] - d1[j];
            float ad2 = fabsf(d2);
            ad2_sum += ad2; ad2_sq += ad2 * ad2;
        }
        float ad2_mean = ad2_sum / 62.0f;
        float ad2_var = ad2_sq / 62.0f - ad2_mean * ad2_mean;
        feat[12] = ad2_mean;
        feat[13] = ad2_var > 0 ? sqrtf(ad2_var) : 0.0f;

        /* normalize and classify */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < nF; j++) {
            float f_norm = (feat[j] - f_mean[j]) / f_std[j];
            for (int c = 0; c < C; c++) score[c] += f_norm * W[(long)j * C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```