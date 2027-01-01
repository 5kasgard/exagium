```hypothesis
Family: label-temporal (linear model with handcrafted temporal features).
Why: Anomalies (spike, level shift, frequency change) create distinct temporal patterns that per-position linear models miss. Global statistics (mean, std, range) and difference features (mean/max abs diff, autocorrelation) capture these efficiently with minimal compute.
Failure: Dev accuracy ≤ label-linear, or CPU cost per item >2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, chosen a priori)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 0  # linear model

# Extra features: 10 handcrafted temporal features
EXTRA_NAMES = [
    "mean", "std", "range",
    "mean_abs_diff1", "max_abs_diff1",
    "mean_abs_diff2",
    "autocorr1", "autocorr2",
    "energy_diff1", "skewness"
]
E = len(EXTRA_NAMES)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_extra(X):  # X: (n, 64) uint8 -> (n, E) float32
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, E), dtype=np.float32)
    for i in range(n):
        x = Xf[i]
        mu = x.mean()
        sd = x.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.max() - x.min()
        diff1 = np.abs(np.diff(x))
        feats[i, 3] = diff1.mean()
        feats[i, 4] = diff1.max()
        diff2 = np.abs(np.diff(x, n=2))
        feats[i, 5] = diff2.mean()
        # autocorr lag 1
        if sd > 0:
            x1 = x[:-1]; x2 = x[1:]
            mu1 = x1.mean(); mu2 = x2.mean()
            sd1 = x1.std(); sd2 = x2.std()
            if sd1 > 0 and sd2 > 0:
                feats[i, 6] = ((x1 - mu1) * (x2 - mu2)).mean() / (sd1 * sd2)
            # autocorr lag 2
            x1 = x[:-2]; x2 = x[2:]
            mu1 = x1.mean(); mu2 = x2.mean()
            sd1 = x1.std(); sd2 = x2.std()
            if sd1 > 0 and sd2 > 0:
                feats[i, 7] = ((x1 - mu1) * (x2 - mu2)).mean() / (sd1 * sd2)
        feats[i, 8] = (diff1 ** 2).mean()
        if sd > 0:
            feats[i, 9] = ((x - mu) ** 3).mean() / (sd ** 3)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    # Per-position z-scoring
    mu_pos = X.mean(axis=0).astype(np.float32)
    sd_pos = X.std(axis=0).astype(np.float32)
    sd_pos[sd_pos == 0] = 1.0
    Z_pos = (X.astype(np.float32) - mu_pos) / sd_pos  # (n, d)

    # Extra features
    Z_extra = compute_extra(X)
    mu_extra = Z_extra.mean(axis=0).astype(np.float32)
    sd_extra = Z_extra.std(axis=0).astype(np.float32)
    sd_extra[sd_extra == 0] = 1.0
    Z_extra_norm = (Z_extra - mu_extra) / sd_extra

    # Concatenate
    Z = np.concatenate([Z_pos, Z_extra_norm], axis=1).astype(np.float32)  # (n, d+E)
    n, k = Z.shape
    assert k == d + E

    rng = np.random.default_rng(SEED)
    # Linear weights: (k, C)
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build per-position lookup tables T[d][256][C]
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        for b in range(256):
            T[j, b] = ((b - mu_pos[j]) / sd_pos[j]) * W1[j]

    # Extra feature weights
    W_extra = W1[d:]  # (E, C)

    # Pack weights.bin
    # Magic: 0x54424C32 ("TBL2")
    out = struct.pack("<4i", 0x54424C32, d, C, E)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W_extra.astype("<f4").tobytes()
    out += mu_extra.astype("<f4").tobytes()
    out += sd_extra.astype("<f4").tobytes()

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
    if (nw < 16 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3];
    if (d != 64 || C != 2 || E != 10) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected size: 16 + 4*(d*256*C + C + E*C + E + E)
    long expected = 16 + 4L * ((long)d * 256 * C + C + (long)E * C + E + E);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;
    const float *W_extra = b1 + C;
    const float *mu_extra = W_extra + (long)E * C;
    const float *sd_extra = mu_extra + E;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *extra = malloc(sizeof(float) * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize with bias
        for (int c = 0; c < C; c++) acc[c] = b1[c];

        // Per-position contributions
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }

        // Compute extra features from xi (64 bytes)
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        extra[0] = mean;

        // 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float sd = sqrtf(var / 64.0f);
        extra[1] = sd;

        // 2: range
        float minv = xf[0], maxv = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        extra[2] = maxv - minv;

        // 3: mean_abs_diff1, 4: max_abs_diff1
        float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float diff = fabsf(xf[j+1] - xf[j]);
            sum_abs_diff1 += diff;
            if (diff > max_abs_diff1) max_abs_diff1 = diff;
        }
        extra[3] = sum_abs_diff1 / 63.0f;
        extra[4] = max_abs_diff1;

        // 5: mean_abs_diff2
        float sum_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float diff = fabsf(xf[j+2] - 2.0f*xf[j+1] + xf[j]);
            sum_abs_diff2 += diff;
        }
        extra[5] = sum_abs_diff2 / 62.0f;

        // 6: autocorr1
        if (sd > 0.0f) {
            float sum1 = 0.0f, sum2 = 0.0f;
            for (int j = 0; j < 63; j++) { sum1 += xf[j]; sum2 += xf[j+1]; }
            float mean1 = sum1 / 63.0f, mean2 = sum2 / 63.0f;
            float var1 = 0.0f, var2 = 0.0f, cov = 0.0f;
            for (int j = 0; j < 63; j++) {
                float d1 = xf[j] - mean1;
                float d2 = xf[j+1] - mean2;
                var1 += d1 * d1;
                var2 += d2 * d2;
                cov += d1 * d2;
            }
            float sd1 = sqrtf(var1 / 63.0f);
            float sd2 = sqrtf(var2 / 63.0f);
            if (sd1 > 0.0f && sd2 > 0.0f) extra[6] = cov / (63.0f * sd1 * sd2);
            else extra[6] = 0.0f;

            // 7: autocorr2
            sum1 = 0.0f; sum2 = 0.0f;
            for (int j = 0; j < 62; j++) { sum1 += xf[j]; sum2 += xf[j+2]; }
            mean1 = sum1 / 62.0f; mean2 = sum2 / 62.0f;
            var1 = 0.0f; var2 = 0.0f; cov = 0.0f;
            for (int j = 0; j < 62; j++) {
                float d1 = xf[j] - mean1;
                float d2 = xf[j+2] - mean2;
                var1 += d1 * d1;
                var2 += d2 * d2;
                cov += d1 * d2;
            }
            sd1 = sqrtf(var1 / 62.0f);
            sd2 = sqrtf(var2 / 62.0f);
            if (sd1 > 0.0f && sd2 > 0.0f) extra[7] = cov / (62.0f * sd1 * sd2);
            else extra[7] = 0.0f;
        } else {
            extra[6] = 0.0f;
            extra[7] = 0.0f;
        }

        // 8: energy_diff1
        float energy = 0.0f;
        for (int j = 0; j < 63; j++) {
            float diff = xf[j+1] - xf[j];
            energy += diff * diff;
        }
        extra[8] = energy / 63.0f;

        // 9: skewness
        if (sd > 0.0f) {
            float skew = 0.0f;
            for (int j = 0; j < 64; j++) {
                float d = xf[j] - mean;
                skew += d * d * d;
            }
            extra[9] = skew / (64.0f * sd * sd * sd);
        } else {
            extra[9] = 0.0f;
        }

        // Normalize extra features and add weighted contributions
        for (int e = 0; e < E; e++) {
            float norm = (extra[e] - mu_extra[e]) / sd_extra[e];
            const float *w = W_extra + (long)e * C;
            for (int c = 0; c < C; c++) acc[c] += norm * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```