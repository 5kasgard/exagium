```hypothesis
Family: feat-linear (linear model on 16 handcrafted time-series features).
Why: The anomalies (spike, level shift, frequency change) manifest in statistics like differences, autocorrelation, and residuals from a linear trend. A linear model on these 16 features should capture them better than raw-byte linear regression, with minimal inference cost (16 features + dot product).
Failure signal: If dev accuracy does not exceed label-linear, the raw byte positions already suffice for a linear separator or the features are not discriminative enough.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FEATS = 16
MAGIC = 0x46454154  # 'FEAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255  ->  x = (byte/255)*8 - 4
    return (bytes_arr.astype(np.float64) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n, 64) float64
    feats = np.zeros((n, NUM_FEATS), dtype=np.float64)
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        diff = x[1:] - x[:-1]
        adiff = np.abs(diff)
        feats[i, 4] = adiff.mean()
        feats[i, 5] = diff.std()
        feats[i, 6] = diff.max()
        feats[i, 7] = diff.min()
        diff2 = x[2:] - 2*x[1:-1] + x[:-2]
        adiff2 = np.abs(diff2)
        feats[i, 8] = adiff2.mean()
        # autocorr lag1
        x1 = x[:-1]; x2 = x[1:]
        if sd > 0:
            feats[i, 9] = ((x1 - mu) * (x2 - mu)).mean() / (sd * sd)
            # autocorr lag2
            x3 = x[2:]
            feats[i, 10] = ((x1[:-1] - mu) * (x3 - mu)).mean() / (sd * sd)
        else:
            feats[i, 9] = 0.0
            feats[i, 10] = 0.0
        feats[i, 11] = (diff2 * diff2).sum()  # energy high freq
        half1 = x[:32].mean()
        half2 = x[32:].mean()
        feats[i, 12] = half1 / (half2 + 1e-8)
        # linear trend residual max
        t = np.arange(64, dtype=np.float64)
        A = np.vstack([t, np.ones(64)]).T
        coeff, *_ = np.linalg.lstsq(A, x, rcond=None)
        trend = A @ coeff
        feats[i, 13] = np.abs(x - trend).max()
        # kurtosis and skewness
        if sd > 0:
            z = (x - mu) / sd
            feats[i, 14] = (z**4).mean() - 3.0
            feats[i, 15] = (z**3).mean()
        else:
            feats[i, 14] = 0.0
            feats[i, 15] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # compute features
    Z = compute_features(X_bytes)  # (n, 16) float64
    # normalize features on training set
    f_mu = Z.mean(axis=0)
    f_sd = Z.std(axis=0)
    f_sd[f_sd == 0] = 1.0
    Z_norm = ((Z - f_mu) / f_sd).astype(np.float32)

    n, k = Z_norm.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, num_feats, num_classes, f_mu[16], f_sd[16], W[16][2], b[2] all float32 little-endian
    out = struct.pack("<3i", MAGIC, NUM_FEATS, C)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_feats = hdr[1], C = hdr[2];
    if (num_feats != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)num_feats * 4 * 2 + (long)num_feats * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *f_mu = (float *)(wb + 12);
    float *f_sd = f_mu + num_feats;
    float *W = f_sd + num_feats;
    float *b = W + (long)num_feats * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // compute 16 features
        float mu = 0.0f, sd = 0.0f;
        for (int j = 0; j < 64; j++) mu += xf[j];
        mu /= 64.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mu; sd += d * d; }
        sd = sqrtf(sd / 64.0f);
        feats[0] = mu;
        feats[1] = sd;
        float mx = xf[0], mn = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] > mx) mx = xf[j]; if (xf[j] < mn) mn = xf[j]; }
        feats[2] = mx;
        feats[3] = mn;

        float diff[63], adiff_sum = 0.0f, diff_sq = 0.0f, diff_max = -1e9f, diff_min = 1e9f;
        for (int j = 0; j < 63; j++) {
            diff[j] = xf[j+1] - xf[j];
            float ad = fabsf(diff[j]);
            adiff_sum += ad;
            diff_sq += diff[j] * diff[j];
            if (diff[j] > diff_max) diff_max = diff[j];
            if (diff[j] < diff_min) diff_min = diff[j];
        }
        feats[4] = adiff_sum / 63.0f;
        feats[5] = sqrtf(diff_sq / 63.0f - (adiff_sum/63.0f)*(adiff_sum/63.0f));
        feats[6] = diff_max;
        feats[7] = diff_min;

        float diff2[62], adiff2_sum = 0.0f, diff2_sq = 0.0f;
        for (int j = 0; j < 62; j++) {
            diff2[j] = xf[j+2] - 2.0f * xf[j+1] + xf[j];
            adiff2_sum += fabsf(diff2[j]);
            diff2_sq += diff2[j] * diff2[j];
        }
        feats[8] = adiff2_sum / 62.0f;

        // autocorr lag1
        float ac1 = 0.0f, ac2 = 0.0f;
        if (sd > 0.0f) {
            for (int j = 0; j < 63; j++) ac1 += (xf[j] - mu) * (xf[j+1] - mu);
            feats[9] = ac1 / (63.0f * sd * sd);
            for (int j = 0; j < 62; j++) ac2 += (xf[j] - mu) * (xf[j+2] - mu);
            feats[10] = ac2 / (62.0f * sd * sd);
        } else {
            feats[9] = 0.0f; feats[10] = 0.0f;
        }
        feats[11] = diff2_sq;

        float half1 = 0.0f, half2 = 0.0f;
        for (int j = 0; j < 32; j++) half1 += xf[j];
        for (int j = 32; j < 64; j++) half2 += xf[j];
        half1 /= 32.0f; half2 /= 32.0f;
        feats[12] = half1 / (half2 + 1e-8f);

        // linear trend residual max
        float sum_t = 0.0f, sum_t2 = 0.0f, sum_y = 0.0f, sum_ty = 0.0f;
        for (int j = 0; j < 64; j++) {
            float t = (float)j;
            sum_t += t; sum_t2 += t*t; sum_y += xf[j]; sum_ty += t * xf[j];
        }
        float det = 64.0f * sum_t2 - sum_t * sum_t;
        float a = (64.0f * sum_ty - sum_t * sum_y) / det;
        float b_lin = (sum_t2 * sum_y - sum_t * sum_ty) / det;
        float max_res = 0.0f;
        for (int j = 0; j < 64; j++) {
            float trend = a * j + b_lin;
            float res = fabsf(xf[j] - trend);
            if (res > max_res) max_res = res;
        }
        feats[13] = max_res;

        // kurtosis and skewness
        if (sd > 0.0f) {
            float kurt = 0.0f, skew = 0.0f;
            for (int j = 0; j < 64; j++) {
                float z = (xf[j] - mu) / sd;
                float z2 = z * z; float z3 = z2 * z; float z4 = z2 * z2;
                kurt += z4; skew += z3;
            }
            feats[14] = kurt / 64.0f - 3.0f;
            feats[15] = skew / 64.0f;
        } else {
            feats[14] = 0.0f; feats[15] = 0.0f;
        }

        // normalize
        for (int f = 0; f < 16; f++) feats[f] = (feats[f] - f_mu[f]) / f_sd[f];

        // linear scores
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < 16; f++) s += feats[f] * W[(long)f * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```