```hypothesis
Family: label-tsfeat (time-series feature logistic regression).
Why: The anomalies (spike, level shift, frequency change) are global signal properties. Eight hand-crafted features (mean, std, max abs deviation from median, autocorrelations at lags 1–3, zero-crossings of first difference, sum of squared first differences) capture these with only 16 learned weights, far fewer than the 16k of label-linear, so it should generalize better and infer faster.
Failure: If anomalies are better detected by local byte patterns than by global statistics, accuracy will not beat label-linear.
```

```python
"""label-tsfeat: time-series feature logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # 'TSFL'
NFEAT = 8
CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    for i in range(n):
        x = X[i].astype(np.float32)
        mean = x.mean()
        std = x.std()
        # median
        sorted_x = np.sort(x)
        median = (sorted_x[31] + sorted_x[32]) * 0.5
        f[i, 0] = mean
        f[i, 1] = std
        f[i, 2] = np.max(np.abs(x - median))
        # autocorrelations
        xc = x - mean
        var = np.sum(xc * xc)
        if var > 0:
            for lag in range(1, 4):
                corr = np.sum(xc[:64-lag] * xc[lag:]) / var
                f[i, 2+lag] = corr
        else:
            f[i, 3:6] = 0.0
        # zero crossings of first diff
        diff = x[1:] - x[:-1]
        signs = np.sign(diff)
        zc = np.sum((signs[:-1] * signs[1:]) < 0)
        f[i, 6] = zc
        # sum of squared first diff
        f[i, 7] = np.sum(diff * diff)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64

    # compute features on all training data
    F = compute_features(X)
    # standardize features using training set statistics
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std  # (n, NFEAT)

    # logistic regression weights: one vector for class 1, class 0 is zero
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT,)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros((), dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid_grad(scores, yy):
        # scores: (batch,) logit for class 1
        p = 1.0 / (1.0 + np.exp(-scores))
        g = p - yy  # derivative of BCE
        return g.astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = sigmoid_grad(scores, yy)  # (batch,)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum()
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, nfeat, nclasses, feat_mean[8], feat_std[8], W[8], b[1], (class0 zeros), (class1 W,b)
    # We store for two classes: class0 all zeros, class1 = learned W,b.
    # Layout: int32 magic, nfeat, nclasses; float32 feat_mean[NFEAT], feat_std[NFEAT];
    #         float32 W0[NFEAT], b0; float32 W1[NFEAT], b1
    W0 = np.zeros(NFEAT, dtype=np.float32)
    b0 = np.float32(0.0)
    W1 = W
    b1 = b
    out = struct.pack("<3i", MAGIC, NFEAT, CLASSES)
    out += feat_mean.tobytes() + feat_std.tobytes()
    out += W0.tobytes() + struct.pack("<f", b0)
    out += W1.tobytes() + struct.pack("<f", b1)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float*)a, fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 8 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (2 * nfeat + 2 * nfeat + 2); // magic(3*4) + mean+std(2*8*4) + W0+b0+W1+b1 (2*8*4+2*4)
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *feat_mean = (float *)(hd + 3);
    float *feat_std  = feat_mean + nfeat;
    float *W0 = feat_std + nfeat;
    float *b0 = W0 + nfeat;
    float *W1 = b0 + 1;
    float *b1 = W1 + nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float sorted[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sorted[j] = v;
            sum += v;
        }
        float mean = sum / 64.0f;

        // std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = sorted[j] - mean;
            var += d * d;
        }
        float std = sqrtf(var / 64.0f);

        // median
        qsort(sorted, 64, sizeof(float), cmp_float);
        float median = (sorted[31] + sorted[32]) * 0.5f;

        // max abs deviation from median
        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float dev = fabsf(sorted[j] - median);
            if (dev > max_dev) max_dev = dev;
        }

        // autocorrelations lags 1-3
        float ac[3] = {0,0,0};
        if (var > 0.0f) {
            for (int lag = 1; lag <= 3; lag++) {
                float cov = 0.0f;
                for (int j = 0; j < 64 - lag; j++) {
                    cov += (xi[j] - mean) * (xi[j+lag] - mean);
                }
                ac[lag-1] = cov / var;
            }
        }

        // first differences
        float diff[63];
        for (int j = 0; j < 63; j++) diff[j] = (float)xi[j+1] - (float)xi[j];

        // zero crossings
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if (diff[j] * diff[j+1] < 0.0f) zc++;
        }

        // sum of squared diff
        float sq_diff = 0.0f;
        for (int j = 0; j < 63; j++) sq_diff += diff[j] * diff[j];

        // assemble features
        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_dev;
        feat[3] = ac[0];
        feat[4] = ac[1];
        feat[5] = ac[2];
        feat[6] = (float)zc;
        feat[7] = sq_diff;

        // standardize
        for (int j = 0; j < 8; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // scores for two classes
        float score0 = *b0;
        float score1 = *b1;
        for (int j = 0; j < 8; j++) {
            score0 += feat[j] * W0[j];
            score1 += feat[j] * W1[j];
        }

        unsigned char pred = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```