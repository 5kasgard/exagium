```hypothesis
Family: label-stat (statistical features + logistic regression).
Why: The anomaly types (spike, level shift, frequency change) are global perturbations of a 64-sample sinusoid.
     Hand-crafted statistics (moments, differences, autocorrelations, zero-crossings) capture these efficiently.
     A linear classifier on ~15 normalized features is tiny, fast, and should outperform per-byte linear which ignores temporal structure.
Failure: If dev accuracy ≤ label-linear (or not yet measured, but clearly worse than 90% given 10% anomaly rate).
```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 15  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float64)
    feats = np.zeros((n, F), dtype=np.float64)
    # 0: mean
    feats[:,0] = x.mean(axis=1)
    # 1: std
    feats[:,1] = x.std(axis=1)
    # 2: skewness
    m3 = ((x - feats[:,0:1])**3).mean(axis=1)
    feats[:,2] = m3 / (feats[:,1]**3 + 1e-12)
    # 3: kurtosis (excess)
    m4 = ((x - feats[:,0:1])**4).mean(axis=1)
    feats[:,3] = m4 / (feats[:,1]**4 + 1e-12) - 3.0
    # 4: mean of first differences
    diff1 = x[:,1:] - x[:,:-1]
    feats[:,4] = diff1.mean(axis=1)
    # 5: std of first differences
    feats[:,5] = diff1.std(axis=1)
    # 6: max absolute first difference
    feats[:,6] = np.abs(diff1).max(axis=1)
    # 7: autocorrelation lag 1
    xc = x - feats[:,0:1]
    num = (xc[:,:-1] * xc[:,1:]).sum(axis=1)
    den = (xc**2).sum(axis=1) + 1e-12
    feats[:,7] = num / den
    # 8: autocorrelation lag 2
    num2 = (xc[:,:-2] * xc[:,2:]).sum(axis=1)
    feats[:,8] = num2 / den
    # 9: autocorrelation lag 4
    num4 = (xc[:,:-4] * xc[:,4:]).sum(axis=1)
    feats[:,9] = num4 / den
    # 10: zero crossings of centered signal
    zc = ((xc[:,:-1] * xc[:,1:]) < 0).sum(axis=1)
    feats[:,10] = zc
    # 11: energy of second differences
    diff2 = x[:,2:] - 2*x[:,1:-1] + x[:,:-2]
    feats[:,11] = (diff2**2).sum(axis=1)
    # 12: min
    feats[:,12] = x.min(axis=1)
    # 13: max
    feats[:,13] = x.max(axis=1)
    # 14: range
    feats[:,14] = feats[:,13] - feats[:,12]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # feature extraction
    Z = extract_features(X_bytes)
    n, k = Z.shape
    assert k == F
    # normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    Z = Z.astype(np.float32)
    # logistic regression (same as label-linear H=0)
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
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
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, F, H=0, C, mu[F], sd[F], W[F*C], b[C] (all float32 little-endian)
    magic = 0x53544154  # "STAT"
    out = struct.pack("<4i", magic, F, 0, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-stat infer: statistical features + logistic regression.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x53544154), F, H=0, C, mu[F], sd[F], W[F*C], b[C] (all float32 LE). */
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
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || F != 15) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2*F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W  = sd + F;
    const float *b  = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* compute features */
        double sum = 0, sum2 = 0, sum3 = 0, sum4 = 0;
        for (int j = 0; j < 64; j++) {
            double v = xi[j];
            sum  += v;
            sum2 += v*v;
            sum3 += v*v*v;
            sum4 += v*v*v*v;
        }
        double mean = sum / 64.0;
        double m2 = sum2/64.0 - mean*mean;
        double std = sqrt(m2 > 0 ? m2 : 1e-12);
        double m3 = (sum3/64.0 - 3*mean*sum2/64.0 + 2*mean*mean*mean);
        double m4 = (sum4/64.0 - 4*mean*sum3/64.0 + 6*mean*mean*sum2/64.0 - 3*mean*mean*mean*mean);
        double skew = m3 / (std*std*std + 1e-12);
        double kurt = m4 / (std*std*std*std + 1e-12) - 3.0;
        double diff1_sum = 0, diff1_sq = 0, max_abs_diff1 = 0;
        double ac1_num = 0, ac2_num = 0, ac4_num = 0, denom = 0;
        double zero_cross = 0;
        double diff2_sq = 0;
        double vmin = 255, vmax = 0;
        double xc[64];
        for (int j = 0; j < 64; j++) {
            xc[j] = xi[j] - mean;
            if (xi[j] < vmin) vmin = xi[j];
            if (xi[j] > vmax) vmax = xi[j];
        }
        for (int j = 0; j < 63; j++) {
            double d = xc[j+1] - xc[j];
            diff1_sum += d;
            diff1_sq  += d*d;
            double ad = fabs(d);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
            if (xc[j] * xc[j+1] < 0) zero_cross += 1;
        }
        double diff1_mean = diff1_sum / 63.0;
        double diff1_std = sqrt(diff1_sq/63.0 - diff1_mean*diff1_mean);
        if (diff1_std < 0) diff1_std = 0; /* numerical */
        for (int j = 0; j < 63; j++) ac1_num += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) ac2_num += xc[j] * xc[j+2];
        for (int j = 0; j < 60; j++) ac4_num += xc[j] * xc[j+4];
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        double ac1 = ac1_num / (denom + 1e-12);
        double ac2 = ac2_num / (denom + 1e-12);
        double ac4 = ac4_num / (denom + 1e-12);
        for (int j = 0; j < 62; j++) {
            double d2 = xc[j+2] - 2*xc[j+1] + xc[j];
            diff2_sq += d2*d2;
        }
        double range = vmax - vmin;
        /* fill feature array */
        feat[0] = (float)mean;
        feat[1] = (float)std;
        feat[2] = (float)skew;
        feat[3] = (float)kurt;
        feat[4] = (float)diff1_mean;
        feat[5] = (float)diff1_std;
        feat[6] = (float)max_abs_diff1;
        feat[7] = (float)ac1;
        feat[8] = (float)ac2;
        feat[9] = (float)ac4;
        feat[10] = (float)zero_cross;
        feat[11] = (float)diff2_sq;
        feat[12] = (float)vmin;
        feat[13] = (float)vmax;
        feat[14] = (float)range;
        /* normalize */
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - mu[f]) / sd[f];
        }
        /* logistic regression */
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < F; f++) {
            for (int c = 0; c < C; c++) logits[c] += feat[f] * W[f*C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```