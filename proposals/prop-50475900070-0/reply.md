```hypothesis
Family: label-temporal (statistical features + linear classifier). The anomalies (spike, level shift, frequency change) are temporal patterns poorly captured by per-position z-scores. Hand-crafted features (mean, std, min, max, diff stats, zero-crossings, autocorrelations) directly target these patterns. A linear model on 12 features should beat label-linear on dev accuracy with far lower inference cost (12 features vs 64*256 table lookups). Failure mode: if features are insufficiently discriminative or linear separation fails, accuracy will match or trail label-linear.
```

```python
"""label-temporal: statistical features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 12  # number of features
MAGIC = 0x54454D50  # "TEMP"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8
    xf = x.astype(np.float32)
    n = 64
    mu = xf.mean()
    sigma = xf.std()
    if sigma == 0:
        sigma = 1.0
    diff = xf[1:] - xf[:-1]  # 63
    adiff = np.abs(diff)
    # zero crossings of diff
    zc = ((diff[1:] * diff[:-1]) < 0).sum()
    # centered
    xc = xf - mu
    # autocorrelations
    acf1 = np.sum(xc[1:] * xc[:-1]) / (63 * sigma * sigma)
    acf2 = np.sum(xc[2:] * xc[:-2]) / (62 * sigma * sigma)
    acf4 = np.sum(xc[4:] * xc[:-4]) / (60 * sigma * sigma)
    acf8 = np.sum(xc[8:] * xc[:-8]) / (56 * sigma * sigma)
    feats = np.array([
        mu, sigma, xf.min(), xf.max(),
        adiff.max(), adiff.mean(), diff.std(), float(zc),
        acf1, acf2, acf4, acf8
    ], dtype=np.float32)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Extract features
    Z = np.stack([extract_features(X_bytes[i]) for i in range(n)])  # (n, F)

    # Normalize features on training set
    f_mu = Z.mean(axis=0)
    f_sd = Z.std(axis=0)
    f_sd[f_sd == 0] = 1.0
    Z = (Z - f_mu) / f_sd

    rng = np.random.default_rng(SEED)
    # Linear model: W (F, C), b (C)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, C, f_mu[F], f_sd[F], W[F*C], b[C]
    out = struct.pack("<3I", MAGIC, F, C)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Computes 12 statistical features per 64-byte window, normalizes, linear classification. */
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

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float sum = 0.0f, sum_sq = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v; sum_sq += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mu = sum / 64.0f;
    float variance = sum_sq / 64.0f - mu * mu;
    float sigma = (variance > 0.0f) ? sqrtf(variance) : 1.0f;

    float diff[63], adiff[63];
    float max_adiff = 0.0f, sum_adiff = 0.0f, sum_diff = 0.0f, sum_diff_sq = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = xf[i+1] - xf[i];
        diff[i] = d;
        float ad = fabsf(d);
        adiff[i] = ad;
        if (ad > max_adiff) max_adiff = ad;
        sum_adiff += ad;
        sum_diff += d;
        sum_diff_sq += d * d;
    }
    float mean_adiff = sum_adiff / 63.0f;
    float diff_var = sum_diff_sq / 63.0f - (sum_diff / 63.0f) * (sum_diff / 63.0f);
    float diff_std = (diff_var > 0.0f) ? sqrtf(diff_var) : 0.0f;

    int zc = 0;
    for (int i = 1; i < 63; i++) {
        if (diff[i] * diff[i-1] < 0.0f) zc++;
    }

    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mu;

    float acf1 = 0.0f, acf2 = 0.0f, acf4 = 0.0f, acf8 = 0.0f;
    float denom = sigma * sigma;
    for (int i = 1; i < 64; i++) acf1 += xc[i] * xc[i-1];
    for (int i = 2; i < 64; i++) acf2 += xc[i] * xc[i-2];
    for (int i = 4; i < 64; i++) acf4 += xc[i] * xc[i-4];
    for (int i = 8; i < 64; i++) acf8 += xc[i] * xc[i-8];
    acf1 /= (63.0f * denom);
    acf2 /= (62.0f * denom);
    acf4 /= (60.0f * denom);
    acf8 /= (56.0f * denom);

    feat[0] = mu;
    feat[1] = sigma;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = max_adiff;
    feat[5] = mean_adiff;
    feat[6] = diff_std;
    feat[7] = (float)zc;
    feat[8] = acf1;
    feat[9] = acf2;
    feat[10] = acf4;
    feat[11] = acf8;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 12 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 3);
    float *f_mu = ptr; ptr += F;
    float *f_sd = ptr; ptr += F;
    float *W = ptr; ptr += F * C;
    float *b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], norm_feat[12], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) norm_feat[j] = (feat[j] - f_mu[j]) / f_sd[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += norm_feat[j] * W[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```