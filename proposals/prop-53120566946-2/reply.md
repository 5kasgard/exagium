```hypothesis
Family: label-signal-feat. Linear classifier on 10 time-domain features (mean, std, autocorrelations at lags 1–2, zero‑crossing rate, max absolute difference, sum of squared differences, mean/std/autocorr difference between first and second half) computed from the 64 samples. These features capture the sinusoidal structure and the three anomaly types (spike, level shift, frequency change) better than per‑byte linear models. If dev accuracy does not exceed label‑linear by >1%, the features are insufficient.
```

```python
"""Signal-feature linear family for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 0.01, 1e-4, 64, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):  # x: float32[64] in [-4,4]
    n = len(x)
    assert n == 64
    mu = x.mean()
    xc = x - mu
    var = np.dot(xc, xc) / n
    std = math.sqrt(var) if var > 0 else 1.0

    # autocorrelation lags 1, 2
    acf1 = np.dot(xc[:-1], xc[1:]) / (n * var) if var > 0 else 0.0
    acf2 = np.dot(xc[:-2], xc[2:]) / (n * var) if var > 0 else 0.0

    # zero crossings
    zc = np.sum((xc[:-1] * xc[1:]) < 0)

    # differences
    diff = x[1:] - x[:-1]
    max_abs_diff = np.max(np.abs(diff))
    sum_sq_diff = np.dot(diff, diff)

    # half-window stats
    half = n // 2
    mu1, mu2 = x[:half].mean(), x[half:].mean()
    std1 = x[:half].std()
    std2 = x[half:].std()
    xc1 = x[:half] - mu1
    xc2 = x[half:] - mu2
    var1 = np.dot(xc1, xc1) / half
    var2 = np.dot(xc2, xc2) / half
    acf1_1 = np.dot(xc1[:-1], xc1[1:]) / (half * var1) if var1 > 0 else 0.0
    acf1_2 = np.dot(xc2[:-1], xc2[1:]) / (half * var2) if var2 > 0 else 0.0

    feats = np.array([
        mu, std, acf1, acf2, zc, max_abs_diff, sum_sq_diff,
        mu1 - mu2, std1 - std2, acf1_1 - acf1_2
    ], dtype=np.float32)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # dequantize: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # compute features
    n = X.shape[0]
    feats = np.stack([compute_features(X[i]) for i in range(n)])
    d = feats.shape[1]

    # normalize features using training statistics
    rng = np.random.default_rng(SEED)
    mu_f = feats.mean(axis=0)
    std_f = feats.std(axis=0)
    std_f[std_f == 0] = 1.0
    Z = (feats - mu_f) / std_f

    # logistic regression weights (one output for class 1)
    W = (rng.uniform(-1, 1, d) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.float32(0.0)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid_grad(logits, labels):
        # logits: (batch,), labels: (batch,) 0/1
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = p - labels
        return grad.astype(np.float32)

    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = sigmoid_grad(logits, yy)  # (batch,)
            grad_W = z.T @ g / len(yy) + L2 * W
            grad_b = g.mean()
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # magic 0x5349474C ("SIGL"), n_features, n_classes (2), then per-feature mean,std, then weights, bias
    magic = 0x5349474C
    out = struct.pack("<3i", magic, d, C)
    out += mu_f.astype("<f4").tobytes()
    out += std_f.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Signal-feature linear infer for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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

static void compute_features(const unsigned char *bytes, float *feats) {
    // dequantize to float[64]
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mu = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mu; var += d * d; }
    var /= 64.0f;
    float std = var > 0.0f ? sqrtf(var) : 1.0f;

    // autocorr lag 1, 2
    float acf1 = 0.0f, acf2 = 0.0f;
    if (var > 0.0f) {
        for (int i = 0; i < 63; i++) acf1 += (x[i] - mu) * (x[i+1] - mu);
        acf1 /= (64.0f * var);
        for (int i = 0; i < 62; i++) acf2 += (x[i] - mu) * (x[i+2] - mu);
        acf2 /= (64.0f * var);
    }

    // zero crossings
    int zc = 0;
    for (int i = 0; i < 63; i++) if ((x[i] - mu) * (x[i+1] - mu) < 0.0f) zc++;

    // differences
    float max_abs_diff = 0.0f, sum_sq_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = x[i] - x[i-1];
        float ad = fabsf(d);
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_sq_diff += d * d;
    }

    // half-window stats
    int half = 32;
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < half; i++) sum1 += x[i];
    for (int i = half; i < 64; i++) sum2 += x[i];
    float mu1 = sum1 / half, mu2 = sum2 / half;

    float var1 = 0.0f, var2 = 0.0f;
    for (int i = 0; i < half; i++) { float d = x[i] - mu1; var1 += d * d; }
    for (int i = half; i < 64; i++) { float d = x[i] - mu2; var2 += d * d; }
    var1 /= half; var2 /= half;
    float std1 = var1 > 0.0f ? sqrtf(var1) : 1.0f;
    float std2 = var2 > 0.0f ? sqrtf(var2) : 1.0f;

    float acf1_1 = 0.0f, acf1_2 = 0.0f;
    if (var1 > 0.0f) {
        for (int i = 0; i < half-1; i++) acf1_1 += (x[i] - mu1) * (x[i+1] - mu1);
        acf1_1 /= (half * var1);
    }
    if (var2 > 0.0f) {
        for (int i = half; i < 63; i++) acf1_2 += (x[i] - mu2) * (x[i+1] - mu2);
        acf1_2 /= (half * var2);
    }

    feats[0] = mu;
    feats[1] = std;
    feats[2] = acf1;
    feats[3] = acf2;
    feats[4] = (float)zc;
    feats[5] = max_abs_diff;
    feats[6] = sum_sq_diff;
    feats[7] = mu1 - mu2;
    feats[8] = std1 - std2;
    feats[9] = acf1_1 - acf1_2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x5349474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C != 2 || d != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * d + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu_f = (const float *)(hd + 4);
    const float *std_f = mu_f + d;
    const float *W = std_f + d;
    const float *b = W + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[10], z[10];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < d; j++) z[j] = (feats[j] - mu_f[j]) / std_f[j];
        float score = b[0];
        for (int j = 0; j < d; j++) score += z[j] * W[j];
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```