```hypothesis
Family: tsfeat (time-series feature extraction + linear classifier).
Why: Anomalies (spike, level shift, frequency change) in 64-sample quantized sinusoids produce distinct statistical signatures. A small set of handcrafted features (mean, std, max deviation, zero crossings, first-difference stats, lag-1 autocorrelation) captures these with ~11 dimensions, enabling a tiny linear model that should match CNN accuracy at far lower inference cost.
Failure: If dev accuracy < 0.97 or instructions/item > 10k, the feature set is insufficient or too costly.
```

```python
"""tsfeat: time-series feature extraction + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (11): mean, std, max, min, max_abs_dev, mean_abs_dev, zero_crossings,
               mean_diff, std_diff, max_abs_diff, autocorr_lag1.
Linear softmax with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights format: magic(0x54534654), F, C, mean[F], std[F], weight[F*C], bias[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534654  # 'TSFT'
F = 11  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    x = X.astype(np.float32)  # 0..255
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        sd = xi.std()
        feat[i, 0] = mu
        feat[i, 1] = sd if sd > 0 else 1.0
        feat[i, 2] = xi.max()
        feat[i, 3] = xi.min()
        dev = np.abs(xi - mu)
        feat[i, 4] = dev.max()
        feat[i, 5] = dev.mean()
        # zero crossings of (xi - mu)
        z = xi - mu
        crossings = ((z[:-1] * z[1:]) < 0).sum()
        feat[i, 6] = float(crossings)
        # first differences
        diff = xi[1:] - xi[:-1]
        feat[i, 7] = diff.mean()
        feat[i, 8] = diff.std() if diff.std() > 0 else 1.0
        feat[i, 9] = np.abs(diff).max()
        # autocorrelation lag 1
        if sd > 0:
            ac = np.corrcoef(xi[:-1], xi[1:])[0, 1]
            feat[i, 10] = ac if not np.isnan(ac) else 0.0
        else:
            feat[i, 10] = 0.0
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    C = card["classes"]

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # feature extraction
    Z = extract_features(X_bytes)  # (n, F) float32
    # z-score features using training statistics
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std  # (n, F)

    rng = np.random.default_rng(SEED)
    # linear model: W (F, C), b (C)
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

    # pack weights: magic, F, C, mean[F], std[F], weight[F*C], bias[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major F*C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x54534654), int32 F, int32 C, float32 mean[F], std[F], weight[F*C], bias[C]. */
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

static void compute_features(const unsigned char *x, float *feat, const float *f_mean, const float *f_std) {
    // x: 64 uint8_t
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mu = sum / 64.0f;

    float var = 0.0f;
    float maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        float d = v - mu;
        var += d * d;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float sd = sqrtf(var / 64.0f);
    if (sd == 0.0f) sd = 1.0f;

    float max_abs_dev = 0.0f, mean_abs_dev = 0.0f;
    int zero_cross = 0;
    float prev_z = x[0] - mu;
    for (int i = 1; i < 64; i++) {
        float z = x[i] - mu;
        float abs_z = fabsf(z);
        if (abs_z > max_abs_dev) max_abs_dev = abs_z;
        mean_abs_dev += abs_z;
        if (prev_z * z < 0.0f) zero_cross++;
        prev_z = z;
    }
    mean_abs_dev /= 64.0f;

    // first differences
    float diff_sum = 0.0f, diff_var = 0.0f, max_abs_diff = 0.0f;
    float prev = x[0];
    for (int i = 1; i < 64; i++) {
        float d = x[i] - prev;
        diff_sum += d;
        float abs_d = fabsf(d);
        if (abs_d > max_abs_diff) max_abs_diff = abs_d;
        prev = x[i];
    }
    float diff_mean = diff_sum / 63.0f;
    prev = x[1] - x[0];
    for (int i = 2; i < 64; i++) {
        float d = x[i] - x[i-1];
        float dd = d - diff_mean;
        diff_var += dd * dd;
    }
    float diff_sd = sqrtf(diff_var / 63.0f);
    if (diff_sd == 0.0f) diff_sd = 1.0f;

    // autocorrelation lag 1
    float ac = 0.0f;
    if (sd > 0.0f) {
        float cov = 0.0f;
        for (int i = 0; i < 63; i++) {
            cov += (x[i] - mu) * (x[i+1] - mu);
        }
        ac = cov / (63.0f * sd * sd);
        if (isnan(ac)) ac = 0.0f;
    }

    // raw features in order
    float raw[11] = {mu, sd, maxv, minv, max_abs_dev, mean_abs_dev,
                     (float)zero_cross, diff_mean, diff_sd, max_abs_diff, ac};

    // normalize
    for (int i = 0; i < 11; i++) {
        feat[i] = (raw[i] - f_mean[i]) / f_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 11 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, f_mean, f_std);
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) sum += feat[f] * W[f * C + c];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```