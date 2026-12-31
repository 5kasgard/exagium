```hypothesis
Family: anomfeat (hand-crafted temporal features + logistic regression). The three anomaly types (spike, level shift, frequency change) have distinct temporal signatures that per-byte linear models miss. Twenty statistical/differential/spectral features computed per 64-sample window capture these signatures; a linear classifier on standardized features should exceed 0.988 accuracy at ~3k instructions/item. Failure: accuracy ≤ 0.980 or instruction count > 10k.
```
```python
"""anomfeat: temporal feature extractor + logistic regression for anomaly detection.
Features (20): mean, std, min, max, skew, kurtosis, mean|Δ1|, max|Δ1|, mean|Δ2|, max|Δ2|,
half-mean-diff, half-std-diff, zero-cross-rate, ACF[1..4], dominant period (1-32),
high-freq energy (ΣΔ2²), peak count.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'
N_FEAT = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        # basic stats
        mu = xi.mean()
        sd = xi.std()
        f[i, 0] = mu
        f[i, 1] = sd
        f[i, 2] = xi.min()
        f[i, 3] = xi.max()
        # skew, kurtosis
        if sd > 1e-6:
            z = (xi - mu) / sd
            f[i, 4] = (z**3).mean()
            f[i, 5] = (z**4).mean() - 3.0
        # first differences
        d1 = xi[1:] - xi[:-1]
        ad1 = np.abs(d1)
        f[i, 6] = ad1.mean()
        f[i, 7] = ad1.max()
        # second differences
        d2 = d1[1:] - d1[:-1]
        ad2 = np.abs(d2)
        f[i, 8] = ad2.mean()
        f[i, 9] = ad2.max()
        # half-window comparisons
        half = 32
        f[i, 10] = xi[:half].mean() - xi[half:].mean()
        f[i, 11] = xi[:half].std() - xi[half:].std()
        # zero crossing rate (crossings of mean)
        zc = ((xi[:-1] - mu) * (xi[1:] - mu) < 0).sum()
        f[i, 12] = zc / 63.0
        # autocorrelation lags 1-4
        xc = xi - mu
        var = (xc**2).sum() or 1.0
        for lag in range(1, 5):
            f[i, 12 + lag] = (xc[:-lag] * xc[lag:]).sum() / var
        # dominant period (lag 1..32 with max ACF)
        best_lag, best_acf = 1, -1.0
        for lag in range(1, 33):
            acf = (xc[:-lag] * xc[lag:]).sum() / var
            if acf > best_acf:
                best_acf, best_lag = acf, lag
        f[i, 17] = float(best_lag)
        # high frequency energy
        f[i, 18] = (ad2**2).sum()
        # peak count (local maxima)
        peaks = ((xi[1:-1] > xi[:-2]) & (xi[1:-1] > xi[2:])).sum()
        f[i, 19] = float(peaks)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    F = extract_features(X)
    # standardize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std < 1e-6] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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

    # pack weights: magic, d, F, C; f_mean[F], f_std[F], W[F][C], b[C]
    out = struct.pack("<4i", MAGIC, 64, N_FEAT, C)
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
 * Computes 20 temporal features per 64-byte window, standardizes, linear classify. */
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
    int32_t *ihd = (int32_t *)hd;
    if (nw < 16 || ihd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = ihd[1], F = ihd[2], C = ihd[3];
    if (d != 64 || F != 20 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expect = 16 + 4L * (F + F + (long)F * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expect); return 3; }

    const float *f_mean = hd + 4;
    const float *f_std  = f_mean + F;
    const float *W      = f_std  + F;
    const float *b      = W      + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // basic stats
        float sum = 0.0f, sum2 = 0.0f;
        float xmin = 255.0f, xmax = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float mu = sum / 64.0f;
        float var = sum2 / 64.0f - mu * mu;
        float sd = var > 1e-6f ? sqrtf(var) : 1.0f;

        feat[0] = mu;
        feat[1] = sd;
        feat[2] = xmin;
        feat[3] = xmax;

        // skew, kurtosis
        if (sd > 1e-6f) {
            float skew = 0.0f, kurt = 0.0f;
            for (int j = 0; j < 64; j++) {
                float z = (xf[j] - mu) / sd;
                float z2 = z * z;
                skew += z * z2;
                kurt += z2 * z2;
            }
            feat[4] = skew / 64.0f;
            feat[5] = kurt / 64.0f - 3.0f;
        } else {
            feat[4] = feat[5] = 0.0f;
        }

        // first differences
        float d1[63], ad1_sum = 0.0f, ad1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            float a = fabsf(d1[j]);
            ad1_sum += a;
            if (a > ad1_max) ad1_max = a;
        }
        feat[6] = ad1_sum / 63.0f;
        feat[7] = ad1_max;

        // second differences
        float d2[62], ad2_sum = 0.0f, ad2_max = 0.0f, hf_energy = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            float a = fabsf(d2[j]);
            ad2_sum += a;
            if (a > ad2_max) ad2_max = a;
            hf_energy += a * a;
        }
        feat[8] = ad2_sum / 62.0f;
        feat[9] = ad2_max;
        feat[18] = hf_energy;

        // half-window comparisons
        float sum_h1 = 0.0f, sum2_h1 = 0.0f;
        float sum_h2 = 0.0f, sum2_h2 = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = xf[j];
            sum_h1 += v; sum2_h1 += v * v;
        }
        for (int j = 32; j < 64; j++) {
            float v = xf[j];
            sum_h2 += v; sum2_h2 += v * v;
        }
        float mu1 = sum_h1 / 32.0f, mu2 = sum_h2 / 32.0f;
        float sd1 = sqrtf(fmaxf(0.0f, sum2_h1/32.0f - mu1*mu1));
        float sd2 = sqrtf(fmaxf(0.0f, sum2_h2/32.0f - mu2*mu2));
        feat[10] = mu1 - mu2;
        feat[11] = sd1 - sd2;

        // zero crossing rate (crossings of mean)
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            if ((xf[j] - mu) * (xf[j+1] - mu) < 0.0f) zc++;
        }
        feat[12] = zc / 63.0f;

        // autocorrelation lags 1-4 and dominant period 1-32
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mu;
        float var_xc = 0.0f;
        for (int j = 0; j < 64; j++) var_xc += xc[j] * xc[j];
        if (var_xc < 1e-6f) var_xc = 1.0f;

        float best_acf = -1.0f; int best_lag = 1;
        for (int lag = 1; lag <= 32; lag++) {
            float acf = 0.0f;
            for (int j = 0; j < 64 - lag; j++) acf += xc[j] * xc[j + lag];
            acf /= var_xc;
            if (lag <= 4) feat[12 + lag] = acf; // indices 13,14,15,16 for lag 1..4
            if (acf > best_acf) { best_acf = acf; best_lag = lag; }
        }
        feat[17] = (float)best_lag;

        // peak count (local maxima)
        int peaks = 0;
        for (int j = 1; j < 63; j++) {
            if (xf[j] > xf[j-1] && xf[j] > xf[j+1]) peaks++;
        }
        feat[19] = (float)peaks;

        // standardize and classify
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) s += feat[j] * W[(long)j * C + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```