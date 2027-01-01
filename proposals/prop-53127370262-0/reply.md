```hypothesis
The anomaly task injects spikes, level shifts, and frequency changes into 64-sample sinusoids. A per-position linear model (label-linear) ignores temporal structure. A tiny fixed feature set (mean, variance, min, max, 1st/2nd difference statistics) captures these anomalies well. A logistic regression on these 10 features (label-stat) should beat label-linear in accuracy while being far cheaper at inference (10 floats vs 64×256 lookup tables).
```

```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # 'STAT'
F = 10  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode(byte_arr):
    """Convert 64 uint8 bytes to float64 in [-4, 4]."""
    return (byte_arr.astype(np.float64) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float64 features."""
    n = X_bytes.shape[0]
    feats = np.zeros((n, F), dtype=np.float64)
    for i in range(n):
        x = decode(X_bytes[i])
        d1 = x[1:] - x[:-1]          # 63 first differences
        d2 = x[2:] - 2*x[1:-1] + x[:-2]  # 62 second differences
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = d1.mean()
        feats[i, 5] = d1.std()
        feats[i, 6] = np.abs(d1).max()
        feats[i, 7] = d2.mean()
        feats[i, 8] = d2.std()
        feats[i, 9] = np.abs(d2).max()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X_bytes.shape[1] == 64

    # Feature extraction
    Z = extract_features(X_bytes).astype(np.float32)  # (n, F)
    n, f = Z.shape
    assert f == F

    # Standardize features on training set
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    # Logistic regression (binary) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, F) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.float32(0.0)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid_grad(scores, yy):
        # scores = Z @ W + b, shape (batch,)
        # gradient of binary cross-entropy w.r.t scores
        p = 1.0 / (1.0 + np.exp(-scores))
        g = p - yy
        return g.astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx].astype(np.float32)
            scores = z @ W + b
            g = sigmoid_grad(scores, yy)  # (batch,)
            grad_W = (z.T @ g) / len(yy) + L2 * W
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

    # Pack weights: magic, F, C, mean[F], std[F], W[F], b
    out = struct.pack("<3i", MAGIC, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * F * 2 + 4L * F + 4;  // magic+F+C + mean+std + W + b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *b    = W + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Decode to float in [-4,4] */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        /* Features */
        float sum = 0, sum2 = 0, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean_x = sum / 64.0f;
        float std_x = sqrtf(sum2/64.0f - mean_x*mean_x);

        float d1_sum = 0, d1_sum2 = 0, d1_maxabs = 0;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            d1_sum += d; d1_sum2 += d*d;
            float ad = fabsf(d); if (ad > d1_maxabs) d1_maxabs = ad;
        }
        float mean_d1 = d1_sum / 63.0f;
        float std_d1 = sqrtf(d1_sum2/63.0f - mean_d1*mean_d1);

        float d2_sum = 0, d2_sum2 = 0, d2_maxabs = 0;
        for (int j = 0; j < 62; j++) {
            float d = xf[j+2] - 2.0f*xf[j+1] + xf[j];
            d2_sum += d; d2_sum2 += d*d;
            float ad = fabsf(d); if (ad > d2_maxabs) d2_maxabs = ad;
        }
        float mean_d2 = d2_sum / 62.0f;
        float std_d2 = sqrtf(d2_sum2/62.0f - mean_d2*mean_d2);

        feat[0] = mean_x; feat[1] = std_x; feat[2] = minv; feat[3] = maxv;
        feat[4] = mean_d1; feat[5] = std_d1; feat[6] = d1_maxabs;
        feat[7] = mean_d2; feat[8] = std_d2; feat[9] = d2_maxabs;

        /* Standardize and score */
        score = *b;
        for (int j = 0; j < F; j++) {
            float z = (feat[j] - mean[j]) / std[j];
            score += z * W[j];
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```