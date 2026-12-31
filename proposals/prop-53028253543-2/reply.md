```hypothesis
Family: anofeat2 (handcrafted anomaly features + logistic regression).
Why: The anomaly types (spike, level shift, frequency change) produce distinct signatures in simple time-series statistics. A small set of 14 features (mean, variance, min, max, skewness, kurtosis, autocorr lag1/2, first/second difference moments, zero-crossings) captures these without the cost of a full neural net. Logistic regression on these features is fast to train and infer, and should match or beat the linear baseline on this structured signal task.
Failure mode: If the anomalies are too subtle or the noise too high for these statistics to separate, accuracy will plateau near the majority floor (~0.90).
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"
VERSION = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def featurize(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, 14), dtype=np.float32)
    # convert to approximate original scale: x = (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    for i in range(n):
        x = X[i]
        # basic stats
        mu = x.mean()
        var = x.var()
        std = math.sqrt(var) if var > 0 else 0.0
        feats[i, 0] = mu
        feats[i, 1] = var
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        # skewness, kurtosis
        if std > 0:
            z = (x - mu) / std
            feats[i, 4] = (z**3).mean()
            feats[i, 5] = (z**4).mean() - 3.0
        else:
            feats[i, 4] = 0.0
            feats[i, 5] = 0.0
        # autocorr lag1, lag2
        if n > 1:
            feats[i, 6] = np.corrcoef(x[:-1], x[1:])[0,1] if std>0 else 0.0
            feats[i, 7] = np.corrcoef(x[:-2], x[2:])[0,1] if std>0 else 0.0
        else:
            feats[i, 6] = 0.0
            feats[i, 7] = 0.0
        # first differences
        d1 = x[1:] - x[:-1]
        feats[i, 8] = d1.mean()
        feats[i, 9] = d1.var()
        feats[i, 10] = d1.max()
        feats[i, 11] = d1.min()
        # second differences
        d2 = d1[1:] - d1[:-1]
        feats[i, 12] = d2.mean()
        feats[i, 13] = d2.var()
        # zero-crossing rate of first difference (already in feats? we use 14 features, so stop at 13)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = featurize(X_bytes)
    n, k = Z.shape

    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    out = struct.pack("<3i", MAGIC, VERSION, k) + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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

static void compute_features(const unsigned char *x, float *feat) {
    // convert to float in original scale
    float X[64];
    for (int i = 0; i < 64; i++) X[i] = (x[i] / 255.0f) * 8.0f - 4.0f;

    // mean, variance, min, max
    float sum = 0.0f, sum2 = 0.0f;
    float mn = X[0], mx = X[0];
    for (int i = 0; i < 64; i++) {
        float v = X[i];
        sum += v;
        sum2 += v * v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    float mu = sum / 64.0f;
    float var = sum2 / 64.0f - mu * mu;
    if (var < 0) var = 0;
    float std = sqrtf(var);
    feat[0] = mu;
    feat[1] = var;
    feat[2] = mn;
    feat[3] = mx;

    // skewness, kurtosis
    float skew = 0.0f, kurt = 0.0f;
    if (std > 0) {
        for (int i = 0; i < 64; i++) {
            float z = (X[i] - mu) / std;
            float z3 = z * z * z;
            float z4 = z3 * z;
            skew += z3;
            kurt += z4;
        }
        skew /= 64.0f;
        kurt = kurt / 64.0f - 3.0f;
    }
    feat[4] = skew;
    feat[5] = kurt;

    // autocorr lag1, lag2
    float ac1 = 0.0f, ac2 = 0.0f;
    if (std > 0) {
        float cov1 = 0.0f, cov2 = 0.0f;
        for (int i = 0; i < 63; i++) cov1 += (X[i] - mu) * (X[i+1] - mu);
        for (int i = 0; i < 62; i++) cov2 += (X[i] - mu) * (X[i+2] - mu);
        ac1 = cov1 / (63.0f * var);
        ac2 = cov2 / (62.0f * var);
    }
    feat[6] = ac1;
    feat[7] = ac2;

    // first differences
    float d1[63];
    float d1_sum = 0.0f, d1_sum2 = 0.0f;
    float d1_max = -1e9f, d1_min = 1e9f;
    for (int i = 0; i < 63; i++) {
        d1[i] = X[i+1] - X[i];
        d1_sum += d1[i];
        d1_sum2 += d1[i] * d1[i];
        if (d1[i] > d1_max) d1_max = d1[i];
        if (d1[i] < d1_min) d1_min = d1[i];
    }
    feat[8] = d1_sum / 63.0f;
    feat[9] = d1_sum2 / 63.0f - feat[8]*feat[8];
    feat[10] = d1_max;
    feat[11] = d1_min;

    // second differences
    float d2_sum = 0.0f, d2_sum2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = d1[i+1] - d1[i];
        d2_sum += d2;
        d2_sum2 += d2 * d2;
    }
    feat[12] = d2_sum / 62.0f;
    feat[13] = d2_sum2 / 62.0f - feat[12]*feat[12];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x414E4F46 || hdr[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int k = hdr[2];
    if (k != 14) { fprintf(stderr, "unexpected feature count %d\n", k); return 3; }
    long expected = 12 + (long)k * 4 * 2 + 4; // magic, version, k, W[k][2], b[2]
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hdr + 3);
    const float *b = W + 2 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        compute_features(xi, feat);
        float score0 = b[0], score1 = b[1];
        for (int j = 0; j < k; j++) {
            score0 += feat[j] * W[j * 2 + 0];
            score1 += feat[j] * W[j * 2 + 1];
        }
        out_byte = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```