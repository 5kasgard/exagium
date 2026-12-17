```hypothesis
Family: label-featmlp (handcrafted time-series features + tiny MLP).  
Why: The anomaly types (spike, level shift, frequency change) create distinct signatures in temporal statistics (differences, autocorrelation, moments) that a linear per-position model cannot capture. A 20-feature vector (mean, std, min, max, range, 1st/2nd diff stats, autocorr lags 1-2, zero-crossings, skew, kurtosis, RMS) compresses each 64-byte window into a fixed-size representation where anomalies become linearly separable. A 16-unit ReLU MLP on top adds minimal non-linearity.  
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or inference cost exceeds 2× label-linear, the feature set is insufficient or the MLP too large.
```

```python
"""label-featmlp: handcrafted features + 1-hidden-layer MLP for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x46454154 ('FEAT'), n_feat, H, C,
feature_means[n_feat], feature_stds[n_feat],
W1[n_feat][H], b1[H], W2[H][C], b2[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 20
MAGIC = 0x46454154  # 'FEAT'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    for i in range(n):
        xi = x[i]
        # 0 mean, 1 std, 2 min, 3 max, 4 range
        f[i, 0] = xi.mean()
        f[i, 1] = xi.std()
        f[i, 2] = xi.min()
        f[i, 3] = xi.max()
        f[i, 4] = f[i, 3] - f[i, 2]
        # first differences
        d1 = xi[1:] - xi[:-1]
        f[i, 5] = d1.mean()
        f[i, 6] = d1.std()
        f[i, 7] = d1.max()
        f[i, 8] = d1.min()
        f[i, 9] = np.abs(d1).mean()
        # second differences
        d2 = d1[1:] - d1[:-1]
        f[i, 10] = d2.mean()
        f[i, 11] = d2.std()
        f[i, 12] = d2.max()
        f[i, 13] = d2.min()
        # autocorrelation lag 1, 2
        xc = xi - xi.mean()
        var = xc.var()
        if var > 0:
            f[i, 14] = (xc[:-1] * xc[1:]).mean() / var
            f[i, 15] = (xc[:-2] * xc[2:]).mean() / var
        else:
            f[i, 14] = 0.0
            f[i, 15] = 0.0
        # zero crossings of centered signal
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        f[i, 16] = float(zc)
        # skewness, kurtosis
        m3 = (xc ** 3).mean()
        m4 = (xc ** 4).mean()
        if var > 0:
            f[i, 17] = m3 / (var ** 1.5)
            f[i, 18] = m4 / (var ** 2) - 3.0
        else:
            f[i, 17] = 0.0
            f[i, 18] = 0.0
        # RMS
        f[i, 19] = np.sqrt((xi ** 2).mean())
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = compute_features(X)
    # normalize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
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
            # forward
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (a1 > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp inference: ./infer weights.bin in.rec N
 * Computes 20 time-series features, normalizes, runs 1-hidden-layer MLP (16 ReLU, 2-class softmax).
 * Output: N records, each 1 byte (class index), prefixed by 4-byte little-endian length. */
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

/* compute 20 features from 64 bytes (uint8) into float array */
static void compute_features(const unsigned char *x, float *feat) {
    double xi[64];
    for (int i = 0; i < 64; i++) xi[i] = (double)x[i];
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += xi[i];
    mean /= 64.0;
    double var = 0.0, minv = xi[0], maxv = xi[0];
    for (int i = 0; i < 64; i++) {
        double d = xi[i] - mean;
        var += d * d;
        if (xi[i] < minv) minv = xi[i];
        if (xi[i] > maxv) maxv = xi[i];
    }
    var /= 64.0;
    double std = sqrt(var);
    feat[0] = (float)mean;
    feat[1] = (float)std;
    feat[2] = (float)minv;
    feat[3] = (float)maxv;
    feat[4] = (float)(maxv - minv);
    /* first differences */
    double d1[63];
    double sum_d1 = 0.0, sum_abs_d1 = 0.0, max_d1 = d1[0], min_d1 = d1[0];
    for (int i = 0; i < 63; i++) {
        d1[i] = xi[i+1] - xi[i];
        sum_d1 += d1[i];
        sum_abs_d1 += fabs(d1[i]);
        if (d1[i] > max_d1) max_d1 = d1[i];
        if (d1[i] < min_d1) min_d1 = d1[i];
    }
    double mean_d1 = sum_d1 / 63.0;
    double var_d1 = 0.0;
    for (int i = 0; i < 63; i++) {
        double d = d1[i] - mean_d1;
        var_d1 += d * d;
    }
    var_d1 /= 63.0;
    feat[5] = (float)mean_d1;
    feat[6] = (float)sqrt(var_d1);
    feat[7] = (float)max_d1;
    feat[8] = (float)min_d1;
    feat[9] = (float)(sum_abs_d1 / 63.0);
    /* second differences */
    double d2[62];
    double sum_d2 = 0.0, max_d2 = d2[0], min_d2 = d2[0];
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        sum_d2 += d2[i];
        if (d2[i] > max_d2) max_d2 = d2[i];
        if (d2[i] < min_d2) min_d2 = d2[i];
    }
    double mean_d2 = sum_d2 / 62.0;
    double var_d2 = 0.0;
    for (int i = 0; i < 62; i++) {
        double d = d2[i] - mean_d2;
        var_d2 += d * d;
    }
    var_d2 /= 62.0;
    feat[10] = (float)mean_d2;
    feat[11] = (float)sqrt(var_d2);
    feat[12] = (float)max_d2;
    feat[13] = (float)min_d2;
    /* autocorrelation lag 1, 2 */
    if (var > 0) {
        double ac1 = 0.0, ac2 = 0.0;
        for (int i = 0; i < 63; i++) ac1 += (xi[i] - mean) * (xi[i+1] - mean);
        for (int i = 0; i < 62; i++) ac2 += (xi[i] - mean) * (xi[i+2] - mean);
        feat[14] = (float)(ac1 / (63.0 * var));
        feat[15] = (float)(ac2 / (62.0 * var));
    } else {
        feat[14] = 0.0f; feat[15] = 0.0f;
    }
    /* zero crossings of centered signal */
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        double a = xi[i] - mean;
        double b = xi[i+1] - mean;
        if (a * b < 0) zc++;
    }
    feat[16] = (float)zc;
    /* skewness, kurtosis */
    if (var > 0) {
        double m3 = 0.0, m4 = 0.0;
        for (int i = 0; i < 64; i++) {
            double d = xi[i] - mean;
            double d2 = d * d;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m3 /= 64.0; m4 /= 64.0;
        feat[17] = (float)(m3 / (var * sqrt(var)));
        feat[18] = (float)(m4 / (var * var) - 3.0);
    } else {
        feat[17] = 0.0f; feat[18] = 0.0f;
    }
    /* RMS */
    double rms = 0.0;
    for (int i = 0; i < 64; i++) rms += xi[i] * xi[i];
    rms = sqrt(rms / 64.0);
    feat[19] = (float)rms;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 20 || H != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 16 + 4L * (2 * n_feat + (long)n_feat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + n_feat;
    const float *W1 = f_std + n_feat;
    const float *b1 = W1 + (long)n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float hidden[16];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        /* normalize */
        for (int j = 0; j < 20; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        /* hidden layer */
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 20; j++) sum += feat[j] * W1[(long)j * 16 + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden[h] * W2[(long)h * 2 + c];
            logits[c] = sum;
        }
        /* argmax (first max wins) */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```