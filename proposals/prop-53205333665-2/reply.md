```hypothesis
The anomaly task injects spikes, level shifts, and frequency changes into 64-sample noisy sinusoids.
Per-position linear models ignore temporal structure; handcrafted time-domain features (mean, std, differences,
autocorrelations, zero-crossings, moments) capture all three anomaly types with ~14 scalars.
Logistic regression on these features should exceed label-linear's 0.9695 dev accuracy at far lower inference cost
(fewer FLOPs, no per-position tables). Failure: dev accuracy ≤ 0.9695 or instructions/item ≥ label-linear.
```
```python
"""anomfeat: handcrafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (14): mean, std, min, max, mean|Δ|, max|Δ|, mean|Δ²|, max|Δ²|, acf1, acf2, zcr, skew, kurt, energy.
Encoding: z-score features on train, then Adam logistic regression (SEED=1, LR=3e-3, L2=1e-4, BATCH=64).
Export: magic 0x414E4F46, F=14, C=2; float32 feat_mean[F], feat_std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"
F = 14  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_uint8):
    """X_uint8: (n, 64) uint8. Returns (n, F) float32 features."""
    n = X_uint8.shape[0]
    # dequantize: (x+4)/8*255 -> x = byte/255*8 - 4
    X = X_uint8.astype(np.float32) * (8.0 / 255.0) - 4.0  # (n, 64)
    feats = np.zeros((n, F), dtype=np.float32)

    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)

    # first differences
    d1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    ad1 = np.abs(d1)
    feats[:, 4] = ad1.mean(axis=1)      # mean |Δ|
    feats[:, 5] = ad1.max(axis=1)       # max |Δ|

    # second differences
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]  # (n, 62)
    ad2 = np.abs(d2)
    feats[:, 6] = ad2.mean(axis=1)      # mean |Δ²|
    feats[:, 7] = ad2.max(axis=1)       # max |Δ²|

    # autocorrelation lag 1, 2
    # acf(k) = sum(x[t]*x[t-k]) / sum(x[t]^2)
    x2 = (X * X).sum(axis=1) + 1e-8
    feats[:, 8] = (X[:, 1:] * X[:, :-1]).sum(axis=1) / x2   # acf1
    feats[:, 9] = (X[:, 2:] * X[:, :-2]).sum(axis=1) / x2   # acf2

    # zero crossing rate (sign changes)
    sgn = np.sign(X)
    zc = (sgn[:, 1:] * sgn[:, :-1] < 0).sum(axis=1).astype(np.float32)
    feats[:, 10] = zc / 63.0

    # skewness, kurtosis (excess)
    mu = feats[:, 0:1]
    sd = feats[:, 1:2] + 1e-8
    z = (X - mu) / sd
    feats[:, 11] = (z ** 3).mean(axis=1)      # skew
    feats[:, 12] = (z ** 4).mean(axis=1) - 3.0  # excess kurtosis

    # energy (sum of squares)
    feats[:, 13] = x2

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # compute features
    Z = compute_features(X_bytes)  # (n, F)
    n, f = Z.shape
    assert f == F

    # z-score features on training data
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((Z - feat_mean) / feat_std).astype(np.float32)

    # logistic regression weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, F, C; feat_mean[F], feat_std[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic 0x414E4F46, F=14, C=2; float32 feat_mean[F], feat_std[F], W[F*C], b[C]. */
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
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 14 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize to float: (byte/255)*8 - 4
        float X[64];
        for (int j = 0; j < 64; j++) X[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // feature computation
        float sum = 0.0f, sum2 = 0.0f;
        float minv = X[0], maxv = X[0];
        for (int j = 0; j < 64; j++) {
            float v = X[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = sqrtf(var > 0 ? var : 1e-8f);

        // first differences
        float mean_ad1 = 0.0f, max_ad1 = 0.0f;
        float mean_ad2 = 0.0f, max_ad2 = 0.0f;
        float acf1_num = 0.0f, acf2_num = 0.0f;
        float zcr = 0.0f;
        float skew_num = 0.0f, kurt_num = 0.0f;
        float x2_sum = sum2;

        for (int j = 1; j < 64; j++) {
            float d1 = X[j] - X[j-1];
            float ad1 = fabsf(d1);
            mean_ad1 += ad1;
            if (ad1 > max_ad1) max_ad1 = ad1;
            acf1_num += X[j] * X[j-1];
            if ((X[j] > 0) != (X[j-1] > 0)) zcr += 1.0f;
        }
        mean_ad1 /= 63.0f;
        zcr /= 63.0f;

        for (int j = 2; j < 64; j++) {
            float d2 = X[j] - 2.0f * X[j-1] + X[j-2];
            float ad2 = fabsf(d2);
            mean_ad2 += ad2;
            if (ad2 > max_ad2) max_ad2 = ad2;
            acf2_num += X[j] * X[j-2];
        }
        mean_ad2 /= 62.0f;

        float acf1 = acf1_num / (x2_sum + 1e-8f);
        float acf2 = acf2_num / (x2_sum + 1e-8f);

        // skew, kurtosis (using z-scores)
        for (int j = 0; j < 64; j++) {
            float z = (X[j] - mean) / std;
            float z2 = z * z;
            skew_num += z * z2;
            kurt_num += z2 * z2;
        }
        float skew = skew_num / 64.0f;
        float kurt = kurt_num / 64.0f - 3.0f;

        // pack features
        feat[0] = mean;       feat[1] = std;        feat[2] = minv;       feat[3] = maxv;
        feat[4] = mean_ad1;   feat[5] = max_ad1;    feat[6] = mean_ad2;   feat[7] = max_ad2;
        feat[8] = acf1;       feat[9] = acf2;       feat[10] = zcr;       feat[11] = skew;
        feat[12] = kurt;      feat[13] = x2_sum;

        // z-score and classify
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < C; c++) logits[c] += z * W[(long)f * C + c];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```