```hypothesis
Family: label-stat (statistical feature extraction + logistic regression).
Why: The anomalies (spike, level shift, frequency change) produce strong signatures in simple statistics: spikes appear as large first differences, level shifts as mean changes and a large first difference at the transition, frequency changes as altered autocorrelation and zero-crossing rates. A linear model on 15 handcrafted features captures these with ~30 parameters, far fewer than label-linear's 16k, so inference is much faster and may generalize better given the small training set.
Failure signal: If dev accuracy falls below label-linear, the feature set is insufficient; we would need to add more features (e.g., higher-order differences, spectral features) or learn a representation.
```

```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54415453  # 'STAT' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float64)
    feats = np.zeros((n, 15), dtype=np.float64)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # first differences
    d1 = np.diff(x, axis=1)  # (n, 63)
    feats[:, 4] = d1.max(axis=1)          # max diff1
    feats[:, 5] = d1.min(axis=1)          # min diff1
    feats[:, 6] = np.abs(d1).max(axis=1)  # max |diff1|
    # second differences
    d2 = np.diff(x, n=2, axis=1)  # (n, 62)
    feats[:, 7] = d2.max(axis=1)
    feats[:, 8] = d2.min(axis=1)
    # zero crossings in d1
    sign_d1 = np.sign(d1)
    zc = np.sum(np.diff(sign_d1, axis=1) != 0, axis=1)
    feats[:, 9] = zc
    # autocorrelations
    std = feats[:, 1]
    for lag, col in [(1, 10), (2, 11), (4, 12)]:
        if lag < 64:
            x1 = x[:, :-lag]
            x2 = x[:, lag:]
            cov = np.mean((x1 - feats[:, 0:1]) * (x2 - feats[:, 0:1]), axis=1)
            feats[:, col] = np.where(std > 0, cov / (std * std), 0.0)
    # 13: energy of second differences (sum of squares)
    feats[:, 13] = np.sum(d2 * d2, axis=1)
    # 14: range (max-min)
    feats[:, 14] = feats[:, 2] - feats[:, 3]
    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # feature extraction
    F = 15
    X = extract_features(X_bytes)  # (n, F) float32
    n = X.shape[0]

    # normalize features (using float64 for stats, store float32)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    X_norm = ((X.astype(np.float64) - mean) / std).astype(np.float32)
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)

    # logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_norm[idx], y[idx]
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, F, C, mean[F], std[F], W[F*C], b[C] (all float32 little-endian)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mean32.tobytes() + std32.tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat inference: ./infer weights.bin in.rec N
 * Computes 15 statistical features per 64-byte window, normalizes, linear classification. */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54415453) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 15 || C != 2) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    size_t expected = 12 + 4L*F*2 + 4L*F*C + 4L*C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *b    = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[15];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features in double for accuracy
        double sum = 0, sum2 = 0;
        int maxv = 0, minv = 255;
        for (int j = 0; j < 64; j++) {
            int v = xi[j];
            sum += v; sum2 += (double)v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        double mean_x = sum / 64.0;
        double var = sum2 / 64.0 - mean_x * mean_x;
        double std_x = var > 0 ? sqrt(var) : 0.0;

        feat[0] = mean_x;
        feat[1] = std_x;
        feat[2] = maxv;
        feat[3] = minv;

        // first differences
        double max_d1 = -1e9, min_d1 = 1e9, max_abs_d1 = 0;
        double prev = xi[0];
        double d1[63];
        for (int j = 1; j < 64; j++) {
            double cur = xi[j];
            double d = cur - prev;
            d1[j-1] = d;
            if (d > max_d1) max_d1 = d;
            if (d < min_d1) min_d1 = d;
            double ad = d >= 0 ? d : -d;
            if (ad > max_abs_d1) max_abs_d1 = ad;
            prev = cur;
        }
        feat[4] = max_d1;
        feat[5] = min_d1;
        feat[6] = max_abs_d1;

        // second differences
        double max_d2 = -1e9, min_d2 = 1e9;
        for (int j = 0; j < 62; j++) {
            double d = d1[j+1] - d1[j];
            if (d > max_d2) max_d2 = d;
            if (d < min_d2) min_d2 = d;
        }
        feat[7] = max_d2;
        feat[8] = min_d2;

        // zero crossings in d1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            double a = d1[j], b_ = d1[j+1];
            if ((a > 0 && b_ < 0) || (a < 0 && b_ > 0)) zc++;
        }
        feat[9] = zc;

        // autocorrelations
        auto acf = [&](int lag) -> double {
            if (std_x == 0) return 0.0;
            double cov = 0;
            for (int j = 0; j < 64 - lag; j++) {
                cov += (xi[j] - mean_x) * (xi[j+lag] - mean_x);
            }
            return cov / (64 - lag) / (std_x * std_x);
        };
        feat[10] = acf(1);
        feat[11] = acf(2);
        feat[12] = acf(4);

        // energy of second differences
        double energy_d2 = 0;
        for (int j = 0; j < 62; j++) {
            double d = d1[j+1] - d1[j];
            energy_d2 += d * d;
        }
        feat[13] = energy_d2;

        // range
        feat[14] = maxv - minv;

        // normalize and compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float x_norm = (float)((feat[f] - mean[f]) / std[f]);
            for (int c = 0; c < C; c++) {
                scores[c] += x_norm * W[(long)f * C + c];
            }
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```