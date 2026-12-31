```hypothesis
Family: tsfeat (time-series features + logistic regression). The 64-sample windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Hand-crafted features (moments, differences, autocorrelations, level-shift contrast) capture these patterns with far fewer parameters than raw-byte models. Logistic regression on ~16 features should match or beat label-linear (which uses 64*256 lookup tables) at much lower inference cost. Failure: dev accuracy below label-linear (~0.97) or instruction count not significantly lower.
```
```python
"""tsfeat: time-series feature extraction + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Features (16): mean, std, min, max, mean|diff1|, max|diff1|, mean|diff2|, max|diff2|,
zero-crossing rate of diff1, autocorr lags 1,2,4,8,16, level-shift (mean2-mean1), skewness.
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs<=100).
Weights file: magic 0x54534654, F=16, C=2, float32 mean[F], std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, C = 16, 2
MAGIC = 0x54534654  # "TSFT"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (n, 64) uint8 -> (n, 16) float32
    n = x.shape[0]
    xf = x.astype(np.float64)
    feats = np.zeros((n, F), np.float64)

    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = xf.mean(axis=1)
    feats[:, 1] = xf.std(axis=1) + 1e-6
    feats[:, 2] = xf.min(axis=1)
    feats[:, 3] = xf.max(axis=1)

    # first differences
    d1 = xf[:, 1:] - xf[:, :-1]           # (n, 63)
    ad1 = np.abs(d1)
    feats[:, 4] = ad1.mean(axis=1)        # mean |diff1|
    feats[:, 5] = ad1.max(axis=1)         # max |diff1|

    # second differences
    d2 = xf[:, 2:] - 2*xf[:, 1:-1] + xf[:, :-2]  # (n, 62)
    ad2 = np.abs(d2)
    feats[:, 6] = ad2.mean(axis=1)        # mean |diff2|
    feats[:, 7] = ad2.max(axis=1)         # max |diff2|

    # 8: zero-crossing rate of diff1 (sign changes / 62)
    sgn = np.sign(d1)
    zc = ((sgn[:, 1:] * sgn[:, :-1]) < 0).sum(axis=1)
    feats[:, 8] = zc / 62.0

    # autocorrelations at lags 1,2,4,8,16
    xc = xf - feats[:, 0:1]
    var = feats[:, 1] ** 2
    for idx, lag in enumerate([1, 2, 4, 8, 16]):
        num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
        den = (64 - lag) * var
        feats[:, 9 + idx] = num / (den + 1e-12)

    # 14: level shift (mean second half - mean first half)
    feats[:, 14] = xf[:, 32:].mean(axis=1) - xf[:, :32].mean(axis=1)

    # 15: skewness
    m3 = ((xc / feats[:, 1:2]) ** 3).mean(axis=1)
    feats[:, 15] = m3

    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # extract features
    Z = extract_features(X_bytes)  # (n, F) float32

    # normalize per feature on training set
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32) + 1e-6
    Z = (Z - f_mean) / f_std

    # logistic regression weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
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

    # pack weights: magic, F, C, mean[F], std[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1).
 * Weights: magic 0x54534654, int32 F=16, C=2, float32 mean[F], std[F], W[F*C], b[C]. */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54534654) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad weights: F=%d C=%d expected 16,2\n", F, C); return 3; }
    long expected = 12L + 4L*F + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + F;
    const float *W      = f_std + F;
    const float *b      = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to double for accumulation */
        double xd[64];
        for (int j = 0; j < 64; j++) xd[j] = (double)xi[j];

        /* 0: mean, 1: std, 2: min, 3: max */
        double sum = 0.0, sum2 = 0.0;
        double xmin = 255.0, xmax = 0.0;
        for (int j = 0; j < 64; j++) {
            double v = xd[j];
            sum += v; sum2 += v*v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        double mean = sum / 64.0;
        double var = sum2/64.0 - mean*mean;
        if (var < 1e-12) var = 1e-12;
        double std = sqrt(var);
        feat[0] = (float)mean;
        feat[1] = (float)std;
        feat[2] = (float)xmin;
        feat[3] = (float)xmax;

        /* first differences */
        double d1[63], ad1_sum = 0.0, ad1_max = 0.0;
        for (int j = 0; j < 63; j++) {
            double d = xd[j+1] - xd[j];
            d1[j] = d;
            double ad = fabs(d);
            ad1_sum += ad;
            if (ad > ad1_max) ad1_max = ad;
        }
        feat[4] = (float)(ad1_sum / 63.0);
        feat[5] = (float)ad1_max;

        /* second differences */
        double ad2_sum = 0.0, ad2_max = 0.0;
        for (int j = 0; j < 62; j++) {
            double d = xd[j+2] - 2.0*xd[j+1] + xd[j];
            double ad = fabs(d);
            ad2_sum += ad;
            if (ad > ad2_max) ad2_max = ad;
        }
        feat[6] = (float)(ad2_sum / 62.0);
        feat[7] = (float)ad2_max;

        /* 8: zero-crossing rate of d1 */
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if (d1[j] == 0.0) continue;
            if (d1[j+1] == 0.0) continue;
            if ((d1[j] > 0.0) != (d1[j+1] > 0.0)) zc++;
        }
        feat[8] = (float)(zc / 62.0);

        /* autocorrelations at lags 1,2,4,8,16 */
        double xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xd[j] - mean;
        int lags[5] = {1, 2, 4, 8, 16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            double num = 0.0;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j+lag];
            double den = (64 - lag) * var;
            feat[9 + li] = (float)(num / (den + 1e-12));
        }

        /* 14: level shift (mean second half - mean first half) */
        double sum_first = 0.0, sum_second = 0.0;
        for (int j = 0; j < 32; j++) sum_first += xd[j];
        for (int j = 32; j < 64; j++) sum_second += xd[j];
        feat[14] = (float)(sum_second/32.0 - sum_first/32.0);

        /* 15: skewness */
        double m3 = 0.0;
        for (int j = 0; j < 64; j++) {
            double z = xc[j] / std;
            m3 += z*z*z;
        }
        feat[15] = (float)(m3 / 64.0);

        /* normalize features */
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        /* logistic regression: score = feat @ W + b */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float v = feat[f];
            for (int c = 0; c < C; c++) score[c] += v * W[(long)f * C + c];
        }

        /* argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```