```hypothesis
Family: label-anomfeat (anomaly-specific feature extractor + linear classifier).
Why: The anomalies (spike ±8σ, level shift +6σ, frequency change) create distinct signatures in
differences, autocorrelation, and outlier counts that raw per-byte linear models miss. 12
hand-crafted features capture these; a linear layer on top is tiny and fast.
Failure signal: dev accuracy ≤ 0.9695 (label-linear) or inference > 5k instructions/item.
```
```python
"""label-anomfeat: 12 anomaly-targeted features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K = 12  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, K), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1) + 1e-6
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    ad1 = np.abs(d1)
    # 4: mean |d1|
    f[:, 4] = ad1.mean(axis=1)
    # 5: max |d1|
    f[:, 5] = ad1.max(axis=1)
    # second differences
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]  # (n, 62)
    ad2 = np.abs(d2)
    # 6: mean |d2|
    f[:, 6] = ad2.mean(axis=1)
    # 7: max |d2|
    f[:, 7] = ad2.max(axis=1)
    # 8: autocorr lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num1 = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-12
    f[:, 8] = num1 / den
    # 9: autocorr lag 2
    num2 = (xm[:, :-2] * xm[:, 2:]).sum(axis=1)
    f[:, 9] = num2 / den
    # 10: zero crossings in d1
    sgn = np.sign(d1)
    zc = ((sgn[:, :-1] * sgn[:, 1:]) < 0).sum(axis=1)
    f[:, 10] = zc.astype(np.float64)
    # 11: energy in d2 (sum of squares)
    f[:, 11] = (d2 * d2).sum(axis=1)
    return f.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)          # (n, K)
    n = F.shape[0]
    # z-score features on training data
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-6
    Z = (F - f_mean) / f_std        # (n, K)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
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
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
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

    # pack weights: magic, K, C, f_mean[K], f_std[K], W[K*C], b[C]
    magic = 0x414E4F4D  # "ANOM"
    out = struct.pack("<3i", magic, K, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat inference: 12 features + linear classifier.
 * ./infer weights.bin in.rec N  -> writes N one-byte class records to stdout. */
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
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = hd[1], C = hd[2];
    if (K != 12 || C != 2) { fprintf(stderr, "bad K/C\n"); return 3; }
    long expected = 12L + 4L * (2L * K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + K;
    const float *W      = f_std  + K;
    const float *b      = W      + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float once
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        feat[0] = mean;

        // 1: std, 2: min, 3: max
        float var = 0.0f, xmin = xf[0], xmax = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var += d * d;
            if (xf[j] < xmin) xmin = xf[j];
            if (xf[j] > xmax) xmax = xf[j];
        }
        float std = sqrtf(var / 64.0f) + 1e-6f;
        feat[1] = std;
        feat[2] = xmin;
        feat[3] = xmax;

        // first differences
        float d1[63], ad1_sum = 0.0f, ad1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j + 1] - xf[j];
            d1[j] = d;
            float ad = fabsf(d);
            ad1_sum += ad;
            if (ad > ad1_max) ad1_max = ad;
        }
        feat[4] = ad1_sum / 63.0f;  // mean |d1|
        feat[5] = ad1_max;          // max |d1|

        // second differences
        float d2[62], ad2_sum = 0.0f, ad2_max = 0.0f, d2_energy = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = xf[j + 2] - 2.0f * xf[j + 1] + xf[j];
            d2[j] = d;
            float ad = fabsf(d);
            ad2_sum += ad;
            if (ad > ad2_max) ad2_max = ad;
            d2_energy += d * d;
        }
        feat[6] = ad2_sum / 62.0f;  // mean |d2|
        feat[7] = ad2_max;          // max |d2|
        feat[11] = d2_energy;       // energy in d2

        // autocorr lag 1 and 2
        float xm[64];
        for (int j = 0; j < 64; j++) xm[j] = xf[j] - mean;
        float den = 0.0f;
        for (int j = 0; j < 64; j++) den += xm[j] * xm[j];
        den += 1e-12f;
        float num1 = 0.0f, num2 = 0.0f;
        for (int j = 0; j < 63; j++) num1 += xm[j] * xm[j + 1];
        for (int j = 0; j < 62; j++) num2 += xm[j] * xm[j + 2];
        feat[8] = num1 / den;
        feat[9] = num2 / den;

        // zero crossings in d1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if (d1[j] == 0.0f) continue;
            if (d1[j + 1] == 0.0f) continue;
            if ((d1[j] > 0.0f) != (d1[j + 1] > 0.0f)) zc++;
        }
        feat[10] = (float)zc;

        // normalize features
        for (int j = 0; j < K; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        // linear classification
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < K; j++) {
            float fj = feat[j];
            score[0] += fj * W[j * C + 0];
            score[1] += fj * W[j * C + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```