```hypothesis
Family: feat-linear. Extract 16 hand-crafted temporal features (mean, std, min, max, 1st/2nd diff stats, zero-crossings, autocorrelations) from each 64-sample window, then train a 2-class linear classifier. Anomalies (spike, level shift, freq change) manifest strongly in derivatives and spectral proxies, which per-byte linear models miss. Failure: dev accuracy ≤ 0.97 (no better than label-linear's 0.9695).
```
```python
"""feat-linear: 16 temporal features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT, NCLASSES = 16, 2
MAGIC = 0x46454154  # 'FEAT'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    ad1 = np.abs(d1)
    f[:, 4] = ad1.mean(axis=1)          # mean |d1|
    f[:, 5] = ad1.max(axis=1)           # max |d1|  (spike detector)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]         # (n, 62)
    ad2 = np.abs(d2)
    f[:, 6] = ad2.mean(axis=1)          # mean |d2|
    f[:, 7] = ad2.max(axis=1)           # max |d2|  (level shift detector)
    # zero crossings of d1
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)
    f[:, 8] = zc.astype(np.float32)     # frequency proxy
    # autocorr lag 1, 2 (mean-centered)
    xc = x - x.mean(axis=1, keepdims=True)
    f[:, 9] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (xc * xc).sum(axis=1).clip(1e-6)
    f[:, 10] = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / (xc * xc).sum(axis=1).clip(1e-6)
    # range
    f[:, 11] = f[:, 3] - f[:, 2]
    # additional: energy in high freq (sum of squared d1)
    f[:, 12] = (d1 * d1).sum(axis=1)
    # skewness approx: mean((x-mean)^3)/std^3
    xc3 = xc ** 3
    f[:, 13] = xc3.mean(axis=1) / (f[:, 1] ** 3 + 1e-6)
    # kurtosis approx: mean((x-mean)^4)/std^4 - 3
    xc4 = xc ** 4
    f[:, 14] = xc4.mean(axis=1) / (f[:, 1] ** 4 + 1e-6) - 3.0
    # peak-to-peak of first diff
    f[:, 15] = d1.max(axis=1) - d1.min(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X_bytes.shape[1] == 64 and card["classes"] == 2

    # Extract features
    F = extract_features(X_bytes)  # (n, 16)
    n, d = F.shape
    assert d == NFEAT

    # Normalize features (train statistics)
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    # Linear classifier: W (16,2), b (2,)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, NCLASSES)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(NCLASSES, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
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
            scores = z @ W + b
            g = softmax_grad(scores, yy)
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

    # Export: magic, nfeat, nclass, f_mean[16], f_std[16], W[16*2], b[2]
    out = struct.pack("<3i", MAGIC, NFEAT, NCLASSES)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-linear inference: ./infer weights.bin in.rec N
 * 16 features from 64 bytes, linear 2-class, argmax. */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 16 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 12 + 4L*(nfeat + nfeat + nfeat*nclass + nclass);
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + nfeat;
    const float *W      = f_std  + nfeat;
    const float *b      = W      + (long)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert to float once */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 0: mean, 1: std, 2: min, 3: max */
        float sum = 0, sq = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sq += v*v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        float mean = sum / 64.0f;
        float var = sq/64.0f - mean*mean;
        float std = sqrtf(var > 0 ? var : 1e-6f);
        feat[0] = mean; feat[1] = std; feat[2] = mn; feat[3] = mx;

        /* First differences */
        float d1[63], ad1_sum = 0, ad1_max = 0, d1_min = 0, d1_max = 0;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            d1[j] = d;
            float ad = fabsf(d);
            ad1_sum += ad;
            if (ad > ad1_max) ad1_max = ad;
            if (d < d1_min) d1_min = d;
            if (d > d1_max) d1_max = d;
        }
        feat[4] = ad1_sum / 63.0f;      // mean |d1|
        feat[5] = ad1_max;              // max |d1|
        feat[15] = d1_max - d1_min;     // peak-to-peak d1

        /* Second differences */
        float ad2_sum = 0, ad2_max = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = d1[j+1] - d1[j];
            float ad2 = fabsf(d2);
            ad2_sum += ad2;
            if (ad2 > ad2_max) ad2_max = ad2;
        }
        feat[6] = ad2_sum / 62.0f;      // mean |d2|
        feat[7] = ad2_max;              // max |d2|

        /* Zero crossings of d1 */
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[8] = (float)zc;

        /* Autocorr lag 1, 2 (mean-centered) */
        float xc[64], xc_sq_sum = 0;
        for (int j = 0; j < 64; j++) { xc[j] = xf[j] - mean; xc_sq_sum += xc[j]*xc[j]; }
        float ac1 = 0, ac2 = 0;
        if (xc_sq_sum > 1e-6f) {
            for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
            for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
            ac1 /= xc_sq_sum; ac2 /= xc_sq_sum;
        }
        feat[9] = ac1; feat[10] = ac2;

        /* Range */
        feat[11] = mx - mn;

        /* Energy in high freq (sum d1^2) */
        float d1_sq = 0;
        for (int j = 0; j < 63; j++) d1_sq += d1[j]*d1[j];
        feat[12] = d1_sq;

        /* Skewness */
        float xc3_sum = 0, xc4_sum = 0;
        for (int j = 0; j < 64; j++) {
            float xc_j = xc[j];
            float xc2 = xc_j * xc_j;
            xc3_sum += xc2 * xc_j;
            xc4_sum += xc2 * xc2;
        }
        float std3 = std*std*std, std4 = std3*std;
        feat[13] = (std3 > 1e-6f) ? (xc3_sum/64.0f) / std3 : 0.0f;
        feat[14] = (std4 > 1e-6f) ? (xc4_sum/64.0f) / std4 - 3.0f : -3.0f;

        /* Normalize and classify */
        for (int c = 0; c < 2; c++) score[c] = b[c];
        for (int f = 0; f < 16; f++) {
            float z = (feat[f] - f_mean[f]) / f_std[f];
            score[0] += z * W[f*2 + 0];
            score[1] += z * W[f*2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```