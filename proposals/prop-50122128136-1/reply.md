```hypothesis
Family: label-feat-linear (feature-engineered logistic regression).
Why: The anomaly types (spike, level shift, frequency change) create distinct signatures in simple time-domain statistics (differences, halves comparison). A linear model on 12 handcrafted features captures these non-linearities while staying extremely fast at inference (O(64) feature extraction + 12x2 dot product). This should beat the per-byte linear model which cannot see temporal patterns.
Failure signal: Dev accuracy <= label-linear baseline (which is ~0.90?); or instruction count per item not significantly lower than label-mlp16.
```

```python
"""label-feat-linear: feature-engineered logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (12): mean, std, max, min, max|diff1|, mean|diff1|, max|diff2|, mean|diff2|,
zero-crossings(diff1), mean_diff_halves, std_diff_halves, (spare).
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic=0x46454154, int32 F, int32 C, float32 mean[F], std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
F = 12  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8
    xf = x.astype(np.float64)
    diff1 = np.diff(xf)                 # 63
    diff2 = np.diff(diff1)              # 62
    feats = np.zeros(F, np.float64)
    feats[0] = xf.mean()
    feats[1] = xf.std()
    feats[2] = xf.max()
    feats[3] = xf.min()
    feats[4] = np.abs(diff1).max()
    feats[5] = np.abs(diff1).mean()
    feats[6] = np.abs(diff2).max()
    feats[7] = np.abs(diff2).mean()
    feats[8] = ((diff1[:-1] * diff1[1:]) < 0).sum()  # zero crossings
    half = 32
    feats[9] = xf[:half].mean() - xf[half:].mean()
    feats[10] = xf[:half].std() - xf[half:].std()
    # feats[11] reserved (0)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    C = card["classes"]
    assert C == 2

    raw_X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = raw_X.shape[0]

    # Feature extraction
    Z = np.zeros((n, F), np.float64)
    for i in range(n):
        Z[i] = extract_features(raw_X[i])

    # Normalize features (mean, std over training set)
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z_norm = ((Z - feat_mean) / feat_std).astype(np.float32)

    # Linear model (logistic regression)
    rng = np.random.default_rng(SEED)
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
            z, yy = Z_norm[idx], y[idx]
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

    # Pack weights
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
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(4), F(4), C(4), mean[F](f4), std[F](f4), W[F*C](f4), b[C](f4). */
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

static void compute_features(const unsigned char *x, double *feats) {
    double xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (double)x[i];

    double sum = 0.0, sum2 = 0.0;
    double maxv = xf[0], minv = xf[0];
    for (int i = 0; i < 64; i++) {
        sum += xf[i];
        sum2 += xf[i] * xf[i];
        if (xf[i] > maxv) maxv = xf[i];
        if (xf[i] < minv) minv = xf[i];
    }
    double mean = sum / 64.0;
    double std = sqrt(sum2 / 64.0 - mean * mean);

    double diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = xf[i+1] - xf[i];

    double max_abs_diff1 = 0.0, sum_abs_diff1 = 0.0;
    for (int i = 0; i < 63; i++) {
        double ad = fabs(diff1[i]);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
        sum_abs_diff1 += ad;
    }
    double mean_abs_diff1 = sum_abs_diff1 / 63.0;

    double diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];

    double max_abs_diff2 = 0.0, sum_abs_diff2 = 0.0;
    for (int i = 0; i < 62; i++) {
        double ad = fabs(diff2[i]);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
        sum_abs_diff2 += ad;
    }
    double mean_abs_diff2 = sum_abs_diff2 / 62.0;

    int zero_cross = 0;
    for (int i = 0; i < 62; i++) {
        if (diff1[i] * diff1[i+1] < 0.0) zero_cross++;
    }

    double sum_first = 0.0, sum2_first = 0.0;
    double sum_second = 0.0, sum2_second = 0.0;
    for (int i = 0; i < 32; i++) {
        sum_first += xf[i];
        sum2_first += xf[i] * xf[i];
    }
    for (int i = 32; i < 64; i++) {
        sum_second += xf[i];
        sum2_second += xf[i] * xf[i];
    }
    double mean_first = sum_first / 32.0;
    double mean_second = sum_second / 32.0;
    double std_first = sqrt(sum2_first / 32.0 - mean_first * mean_first);
    double std_second = sqrt(sum2_second / 32.0 - mean_second * mean_second);

    feats[0] = mean;
    feats[1] = std;
    feats[2] = maxv;
    feats[3] = minv;
    feats[4] = max_abs_diff1;
    feats[5] = mean_abs_diff1;
    feats[6] = max_abs_diff2;
    feats[7] = mean_abs_diff2;
    feats[8] = (double)zero_cross;
    feats[9] = mean_first - mean_second;
    feats[10] = std_first - std_second;
    feats[11] = 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 12 || C != 2) { fprintf(stderr, "bad F or C\n"); return 3; }
    long expected = 12L + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feats_d[12];
    float feats_f[12];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feats_d);
        for (int j = 0; j < F; j++) {
            feats_f[j] = (float)((feats_d[j] - feat_mean[j]) / feat_std[j]);
        }

        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < F; j++) {
            scores[0] += feats_f[j] * W[(long)j * C + 0];
            scores[1] += feats_f[j] * W[(long)j * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```