```hypothesis
Family label-temporal: computes 20 handcrafted temporal features (mean, variance, half-window stats, differences, autocorrelations, zero-crossings, outlier counts) from 64-byte windows, then trains a small logistic regression. Anomalies (spike, level shift, frequency change) manifest in these features, which capture cross-sample structure that per-byte linear models miss. Failure mode: if raw per-byte position embeddings already saturate the signal, or if feature engineering loses critical information.
```
```python
"""label-temporal: temporal features + logistic regression for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: 20 stats capturing mean, spread, half-window contrasts, differences, autocorr, zero-crossings, outliers.
Exported: int32 magic 0x54454D31, F, C; float32 mean[F], std[F], W[C][F], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # 'TEM1'
F = 20  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, F) float32
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feat = np.zeros((n, F), np.float32)

    # basic stats
    mu = x.mean(axis=1)
    sd = x.std(axis=1) + 1e-8
    feat[:, 0] = mu
    feat[:, 1] = sd
    feat[:, 2] = x.min(axis=1)
    feat[:, 3] = x.max(axis=1)
    feat[:, 4] = feat[:, 3] - feat[:, 2]  # range

    # half-window contrasts
    first = x[:, :32]
    second = x[:, 32:]
    feat[:, 5] = first.mean(axis=1) - second.mean(axis=1)
    feat[:, 6] = first.std(axis=1) - second.std(axis=1)

    # first differences
    diff = x[:, 1:] - x[:, :-1]
    abs_diff = np.abs(diff)
    feat[:, 7] = abs_diff.max(axis=1)
    feat[:, 8] = abs_diff.mean(axis=1)

    # zero crossings (relative to mean)
    xc = x - mu[:, None]
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    feat[:, 9] = zc.astype(np.float32)

    # autocorrelations at lags 1,2,4
    for lag, col in [(1, 10), (2, 11), (4, 12)]:
        if lag < d:
            num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
            den = (xc * xc).sum(axis=1) + 1e-8
            feat[:, col] = num / den
        else:
            feat[:, col] = 0.0

    # outlier counts (> mu+2sd, < mu-2sd)
    hi = mu + 2 * sd
    lo = mu - 2 * sd
    feat[:, 13] = (x > hi[:, None]).sum(axis=1).astype(np.float32)
    feat[:, 14] = (x < lo[:, None]).sum(axis=1).astype(np.float32)

    # skewness and kurtosis
    z = (x - mu[:, None]) / sd[:, None]
    feat[:, 15] = (z ** 3).mean(axis=1)
    feat[:, 16] = (z ** 4).mean(axis=1) - 3.0

    # even/odd contrast
    even = x[:, 0::2]
    odd = x[:, 1::2]
    feat[:, 17] = even.mean(axis=1) - odd.mean(axis=1)
    feat[:, 18] = even.std(axis=1) - odd.std(axis=1)

    # energy of first difference
    feat[:, 19] = (diff ** 2).sum(axis=1)

    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = extract_features(X)  # (n, F)
    n, f = Z.shape
    assert f == F

    # normalize features
    fmu = Z.mean(axis=0)
    fsd = Z.std(axis=0) + 1e-8
    Z = (Z - fmu) / fsd

    rng = np.random.default_rng(SEED)
    # logistic regression weights: W[C, F], b[C]
    W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W.T + b  # (batch, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)  # (batch, C)

            gW = grad.T @ z + L2 * W
            gb = grad.sum(axis=0)

            t += 1
            for i, (p, gr) in enumerate(zip(params, [gW, gb])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += fmu.astype("<f4").tobytes()
    out += fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0 or 1). */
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

/* compute 20 features from 64 bytes (uint8) into float[20] */
static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float mu = 0.0f;
    for (int i = 0; i < 64; i++) mu += xf[i];
    mu /= 64.0f;

    float var = 0.0f, xmin = 255.0f, xmax = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mu;
        var += d * d;
        if (xf[i] < xmin) xmin = xf[i];
        if (xf[i] > xmax) xmax = xf[i];
    }
    float sd = sqrtf(var / 64.0f) + 1e-8f;

    feat[0] = mu;
    feat[1] = sd;
    feat[2] = xmin;
    feat[3] = xmax;
    feat[4] = xmax - xmin;

    // half-window
    float sum1 = 0.0f, sum2 = 0.0f, var1 = 0.0f, var2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += xf[i];
    for (int i = 32; i < 64; i++) sum2 += xf[i];
    float mu1 = sum1 / 32.0f, mu2 = sum2 / 32.0f;
    for (int i = 0; i < 32; i++) var1 += (xf[i] - mu1) * (xf[i] - mu1);
    for (int i = 32; i < 64; i++) var2 += (xf[i] - mu2) * (xf[i] - mu2);
    feat[5] = mu1 - mu2;
    feat[6] = sqrtf(var1 / 32.0f) - sqrtf(var2 / 32.0f);

    // first differences
    float max_abs_diff = 0.0f, sum_abs_diff = 0.0f, sum_sq_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = xf[i] - xf[i - 1];
        float ad = fabsf(d);
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_abs_diff += ad;
        sum_sq_diff += d * d;
    }
    feat[7] = max_abs_diff;
    feat[8] = sum_abs_diff / 63.0f;

    // zero crossings
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        float a = xf[i - 1] - mu;
        float b = xf[i] - mu;
        if (a * b < 0.0f) zc++;
    }
    feat[9] = (float)zc;

    // autocorrelations
    float denom = var + 1e-8f;
    for (int lag_idx = 0; lag_idx < 3; lag_idx++) {
        int lag = (lag_idx == 0) ? 1 : (lag_idx == 1 ? 2 : 4);
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) {
            num += (xf[i] - mu) * (xf[i + lag] - mu);
        }
        feat[10 + lag_idx] = num / denom;
    }

    // outlier counts
    float hi = mu + 2.0f * sd;
    float lo = mu - 2.0f * sd;
    int cnt_hi = 0, cnt_lo = 0;
    for (int i = 0; i < 64; i++) {
        if (xf[i] > hi) cnt_hi++;
        if (xf[i] < lo) cnt_lo++;
    }
    feat[13] = (float)cnt_hi;
    feat[14] = (float)cnt_lo;

    // skewness, kurtosis
    float skew = 0.0f, kurt = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = (xf[i] - mu) / sd;
        float z2 = z * z;
        skew += z * z2;
        kurt += z2 * z2;
    }
    feat[15] = skew / 64.0f;
    feat[16] = kurt / 64.0f - 3.0f;

    // even/odd
    float sum_e = 0.0f, sum_o = 0.0f, var_e = 0.0f, var_o = 0.0f;
    int cnt_e = 0, cnt_o = 0;
    for (int i = 0; i < 64; i += 2) { sum_e += xf[i]; cnt_e++; }
    for (int i = 1; i < 64; i += 2) { sum_o += xf[i]; cnt_o++; }
    float mu_e = sum_e / cnt_e, mu_o = sum_o / cnt_o;
    for (int i = 0; i < 64; i += 2) var_e += (xf[i] - mu_e) * (xf[i] - mu_e);
    for (int i = 1; i < 64; i += 2) var_o += (xf[i] - mu_o) * (xf[i] - mu_o);
    feat[17] = mu_e - mu_o;
    feat[18] = sqrtf(var_e / cnt_e) - sqrtf(var_o / cnt_o);

    // energy of first difference
    feat[19] = sum_sq_diff;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 20 || C != 2) { fprintf(stderr, "bad dimensions F=%d C=%d\n", F, C); return 3; }
    long expected = 16L + 4L * (2L * F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmu = (const float *)(hd + 4);
    const float *fsd = fmu + F;
    const float *W = fsd + F;
    const float *b = W + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - fmu[j]) / fsd[j];

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += feat[j] * W[(long)c * F + j];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```