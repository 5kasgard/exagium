```hypothesis
Family: anomfeat (anomaly-specific features + logistic regression). The 3 anomaly types (spike ±8σ, level shift +6σ, frequency change) produce distinct signatures in time-domain statistics. Hand-crafted features (median deviation, half-window mean diff, zero-crossing rates, derivative extremes, autocorrelation) capture these with near-zero false positives. A linear classifier on 15 normalized features should exceed label-linear's 0.9695 at ~1/10th the CPU cost. Failure mode: if quantization destroys the signatures, accuracy drops to ~0.95.
```
```python
"""anomfeat: anomaly detection via 15 hand-crafted features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x414E4F4D, int32 F=15, float32 mean[F], std[F], W[F][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 15  # number of features
C = 2   # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    xf = X.astype(np.float32)
    for i in range(n):
        x = xf[i]
        # 0: mean
        mu = x.mean()
        # 1: std
        sd = x.std() + 1e-6
        # 2: min
        mn = x.min()
        # 3: max
        mx = x.max()
        # 4: median
        med = np.median(x)
        # 5: max abs deviation from median
        mad = np.abs(x - med).max()
        # 6: level shift (first half mean - second half mean)
        lvl = x[:32].mean() - x[32:].mean()
        # 7: zero-crossing rate on demeaned signal
        xd = x - mu
        zc = ((xd[:-1] * xd[1:]) < 0).sum() / 63.0
        # 8: zero-crossing rate difference (first vs second half)
        zc1 = ((xd[:31] * xd[1:32]) < 0).sum() / 31.0
        zc2 = ((xd[32:63] * xd[33:]) < 0).sum() / 31.0
        zcd = zc1 - zc2
        # 9: autocorrelation at lag 1
        ac1 = (xd[:-1] * xd[1:]).sum() / (xd * xd).sum()
        # 10: max abs first difference
        d1 = np.abs(x[1:] - x[:-1]).max()
        # 11: max abs second difference
        d2 = np.abs(x[2:] - 2*x[1:-1] + x[:-2]).max()
        # 12: RMS first difference
        rms1 = math.sqrt(np.mean((x[1:] - x[:-1]) ** 2))
        # 13: RMS second difference
        rms2 = math.sqrt(np.mean((x[2:] - 2*x[1:-1] + x[:-2]) ** 2))
        # 14: peak count (local maxima in demeaned signal)
        peaks = ((xd[1:-1] > xd[:-2]) & (xd[1:-1] > xd[2:])).sum()
        feats[i] = [mu, sd, mn, mx, med, mad, lvl, zc, zcd, ac1, d1, d2, rms1, rms2, peaks]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Extract features
    Z = extract_features(X)  # (n, F) float32

    # Normalize features using training statistics
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std < 1e-6] = 1.0
    Z = (Z - f_mean) / f_std

    # Logistic regression (2-class softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, mean[F], std[F], W[F][2], b[2]
    magic = 0x414E4F4D  # "ANOM"
    out = struct.pack("<2i", magic, F)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anomfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic 0x414E4F4D, int32 F=15, float32 mean[F], std[F], W[F][2], b[2]. */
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

/* Insertion sort for 64 elements (fast for small arrays) */
static void sort64(float *a) {
    for (int i = 1; i < 64; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1];
    if (F != 15) { fprintf(stderr, "bad feature count %d\n", F); return 3; }
    long expected = 8 + 4L * F * 4; /* magic, F, mean[F], std[F], W[F][2], b[2] */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hdr + 2);
    const float *f_std  = f_mean + F;
    const float *W      = f_std + F;      /* [F][2] row-major */
    const float *b      = W + F * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15], z[15], score[2];
    float xf[64], xsorted[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert to float */
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            xf[j] = v;
            sum += v;
            sum2 += v * v;
        }
        float mu = sum / 64.0f;
        float sd = sqrtf(fmaxf(sum2 / 64.0f - mu * mu, 1e-6f));

        /* Median via sort */
        memcpy(xsorted, xf, 64 * sizeof(float));
        sort64(xsorted);
        float med = (xsorted[31] + xsorted[32]) * 0.5f;

        /* Feature 0: mean */
        feat[0] = mu;
        /* Feature 1: std */
        feat[1] = sd;
        /* Feature 2: min */
        feat[2] = xsorted[0];
        /* Feature 3: max */
        feat[3] = xsorted[63];
        /* Feature 4: median */
        feat[4] = med;

        /* Feature 5: max abs deviation from median */
        float mad = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(xf[j] - med);
            if (d > mad) mad = d;
        }
        feat[5] = mad;

        /* Feature 6: level shift (first half mean - second half mean) */
        float sum1 = 0.0f, sum2_ = 0.0f;
        for (int j = 0; j < 32; j++) sum1 += xf[j];
        for (int j = 32; j < 64; j++) sum2_ += xf[j];
        feat[6] = sum1 / 32.0f - sum2_ / 32.0f;

        /* Demeaned signal for ZC and autocorr */
        float xd[64];
        for (int j = 0; j < 64; j++) xd[j] = xf[j] - mu;

        /* Feature 7: zero-crossing rate */
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xd[j] * xd[j + 1] < 0.0f) zc++;
        feat[7] = zc / 63.0f;

        /* Feature 8: ZC rate difference (first vs second half) */
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j < 31; j++) if (xd[j] * xd[j + 1] < 0.0f) zc1++;
        for (int j = 32; j < 63; j++) if (xd[j] * xd[j + 1] < 0.0f) zc2++;
        feat[8] = zc1 / 31.0f - zc2 / 31.0f;

        /* Feature 9: autocorrelation at lag 1 */
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) num += xd[j] * xd[j + 1];
        for (int j = 0; j < 64; j++) den += xd[j] * xd[j];
        feat[9] = (den > 1e-6f) ? num / den : 0.0f;

        /* Feature 10: max abs first difference */
        float max_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(xf[j + 1] - xf[j]);
            if (d > max_d1) max_d1 = d;
        }
        feat[10] = max_d1;

        /* Feature 11: max abs second difference */
        float max_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(xf[j + 2] - 2.0f * xf[j + 1] + xf[j]);
            if (d > max_d2) max_d2 = d;
        }
        feat[11] = max_d2;

        /* Feature 12: RMS first difference */
        float rms1_sum = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j + 1] - xf[j];
            rms1_sum += d * d;
        }
        feat[12] = sqrtf(rms1_sum / 63.0f);

        /* Feature 13: RMS second difference */
        float rms2_sum = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = xf[j + 2] - 2.0f * xf[j + 1] + xf[j];
            rms2_sum += d * d;
        }
        feat[13] = sqrtf(rms2_sum / 62.0f);

        /* Feature 14: peak count (local maxima in demeaned signal) */
        int peaks = 0;
        for (int j = 1; j < 63; j++) if (xd[j] > xd[j - 1] && xd[j] > xd[j + 1]) peaks++;
        feat[14] = (float)peaks;

        /* Normalize features */
        for (int f = 0; f < F; f++) {
            z[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        /* Linear classifier: scores = z @ W + b */
        score[0] = b[0];
        score[1] = b[1];
        for (int f = 0; f < F; f++) {
            score[0] += z[f] * W[f * 2 + 0];
            score[1] += z[f] * W[f * 2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```