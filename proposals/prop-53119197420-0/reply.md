```hypothesis
The anomalies (spike, level shift, frequency change) manifest as distinct changes in global statistics (mean, variance) and local difference distributions. A logistic regression on a small set of handcrafted statistical features (mean, std, min, max, first/second difference moments, lag-1 autocorrelation) should capture these anomalies with far fewer parameters and lower inference cost than per-byte linear models, while achieving higher accuracy because the features are tailored to the anomaly types. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-statlog: logistic regression on handcrafted statistical features for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (10): mean, std, min, max, mean_diff, std_diff, max_abs_diff, mean_diff2, std_diff2, autocorr1.
Exported weights.bin: magic 0x5354414C, nfeat, nclass; float32 mean[10], std[10], w[10], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5354414C  # "STAT"
NFEAT = 10
NCLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float64)
    x = X.astype(np.float64)
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    diff = x[:, 1:] - x[:, :-1]
    f[:, 4] = diff.mean(axis=1)
    f[:, 5] = diff.std(axis=1)
    f[:, 6] = np.abs(diff).max(axis=1)
    diff2 = diff[:, 1:] - diff[:, :-1]
    f[:, 7] = diff2.mean(axis=1)
    f[:, 8] = diff2.std(axis=1)
    # autocorrelation at lag 1
    xm = x - f[:, 0:1]
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    f[:, 9] = np.where(den > 0, num / den, 0.0)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["classes"] == NCLASS

    F = extract_features(X_bytes)
    # Normalize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # Binary logistic regression: weight vector for class 1, bias
    W = (rng.uniform(-1, 1, k) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(1, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid_grad(scores, y_true):
        # scores: (batch,), y_true: (batch,) 0/1
        p = 1.0 / (1.0 + np.exp(-scores))
        grad = p - y_true  # (batch,)
        return grad.astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b[0]
            g = sigmoid_grad(scores, yy)  # (batch,)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum()
            grads = [grad_W, np.array([grad_b], dtype=np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    out = struct.pack("<3i", MAGIC, NFEAT, NCLASS)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statlog inference: ./infer weights.bin in.rec N
 * Computes 10 statistical features per 64-byte window, normalizes, applies logistic regression.
 * Output: one byte per record (0 or 1). */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x5354414C) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t nfeat = *(int32_t*)(wb + 4);
    int32_t nclass = *(int32_t*)(wb + 8);
    if (nfeat != 10 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * nfeat * 2 + 4L * nfeat + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float*)(wb + 12);
    const float *f_std  = f_mean + nfeat;
    const float *W      = f_std + nfeat;
    const float *bias   = W + nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features in double for accuracy, then cast to float
        double sum = 0, sum2 = 0;
        double minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            double v = xi[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        double mean = sum / 64.0;
        double std = sqrt(sum2 / 64.0 - mean * mean);
        if (std < 1e-12) std = 1.0;

        feat[0] = (float)mean;
        feat[1] = (float)std;
        feat[2] = (float)minv;
        feat[3] = (float)maxv;

        // first differences
        double diff_sum = 0, diff_sum2 = 0, max_abs_diff = 0;
        double prev = xi[0];
        for (int j = 1; j < 64; j++) {
            double d = xi[j] - prev;
            diff_sum += d; diff_sum2 += d * d;
            double ad = d >= 0 ? d : -d;
            if (ad > max_abs_diff) max_abs_diff = ad;
            prev = xi[j];
        }
        double diff_mean = diff_sum / 63.0;
        double diff_std = sqrt(diff_sum2 / 63.0 - diff_mean * diff_mean);
        if (diff_std < 1e-12) diff_std = 1.0;

        feat[4] = (float)diff_mean;
        feat[5] = (float)diff_std;
        feat[6] = (float)max_abs_diff;

        // second differences
        double diff2_sum = 0, diff2_sum2 = 0;
        double prev_diff = xi[1] - xi[0];
        for (int j = 2; j < 64; j++) {
            double d = xi[j] - xi[j-1];
            double d2 = d - prev_diff;
            diff2_sum += d2; diff2_sum2 += d2 * d2;
            prev_diff = d;
        }
        double diff2_mean = diff2_sum / 62.0;
        double diff2_std = sqrt(diff2_sum2 / 62.0 - diff2_mean * diff2_mean);
        if (diff2_std < 1e-12) diff2_std = 1.0;

        feat[7] = (float)diff2_mean;
        feat[8] = (float)diff2_std;

        // autocorrelation lag 1
        double num = 0, den = 0;
        for (int j = 0; j < 63; j++) {
            double x1 = xi[j] - mean;
            double x2 = xi[j+1] - mean;
            num += x1 * x2;
            den += x1 * x1;
        }
        double ac1 = (den > 0) ? num / den : 0.0;
        feat[9] = (float)ac1;

        // Normalize and compute score
        float score = bias[0];
        for (int f = 0; f < 10; f++) {
            float z = (feat[f] - f_mean[f]) / f_std[f];
            score += z * W[f];
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```