```hypothesis
The anomaly windows are 64-sample quantized sinusoids where 10% contain a spike, level shift, or frequency change. A per-position linear model (label-linear) ignores temporal structure. A tiny MLP on 16 hand-crafted time-series features (mean, std, max/min, first/second difference statistics, zero-crossings, autocorrelations) captures these anomalies with far fewer parameters and lower inference cost. If dev accuracy does not beat label-linear, the feature set is insufficient or the MLP capacity is too small.
```

```python
"""Feature-MLP family for anomaly detection: 16 hand-crafted features -> 16 ReLU -> 2 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
HIDDEN = 16
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
EPS = 1e-6

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 16), dtype=np.float32)
    x = X.astype(np.float32)
    # 1 mean, 2 std, 3 max, 4 min
    f[:,0] = x.mean(axis=1)
    f[:,1] = x.std(axis=1)
    f[:,2] = x.max(axis=1)
    f[:,3] = x.min(axis=1)
    # first differences
    d1 = x[:,1:] - x[:,:-1]          # (n, 63)
    ad1 = np.abs(d1)
    f[:,4] = ad1.max(axis=1)         # 5 max |d1|
    f[:,5] = d1.mean(axis=1)         # 6 mean d1
    f[:,6] = d1.std(axis=1)          # 7 std d1
    # zero crossings of (x - mean)
    xc = x - f[:,0:1]
    zc = ((xc[:,:-1] * xc[:,1:]) < 0).sum(axis=1)
    f[:,7] = zc.astype(np.float32)   # 8 zero crossings
    # autocorrelations lag 1..4
    for lag in range(1,5):
        num = (xc[:,:-lag] * xc[:,lag:]).sum(axis=1)
        den = (xc*xc).sum(axis=1) + EPS
        f[:,7+lag] = num / den       # 9..12 autocorr lag 1..4
    # second differences
    d2 = x[:,2:] - 2*x[:,1:-1] + x[:,:-2]  # (n, 62)
    ad2 = np.abs(d2)
    f[:,12] = (d2*d2).sum(axis=1)    # 13 sum sq d2
    f[:,13] = ad2.max(axis=1)        # 14 max |d2|
    f[:,14] = ad2.mean(axis=1)       # 15 mean |d2|
    # 16 dynamic range / std
    f[:,15] = (f[:,2] - f[:,3]) / (f[:,1] + EPS)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # compute features on all data
    F = compute_features(X)  # (n, 16)

    # feature normalization on full training set (we hardcode hyperparams, no tuning split used)
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std  = F.std(axis=0).astype(np.float32) + EPS
    Z = (F - f_mean) / f_std  # (n, 16)

    rng = np.random.default_rng(SEED)
    # MLP: 16 -> HIDDEN -> 2
    W1 = (rng.uniform(-1, 1, (16, HIDDEN)) * math.sqrt(6.0 / 16)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gW2 = h_relu.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            gW1 = z.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights.bin: magic, n_feat, hidden, n_class; then f_mean, f_std, W1, b1, W2, b2
    magic = 0x46454154  # "FEAT"
    header = struct.pack("<4i", magic, 16, HIDDEN, C)
    blob = header
    blob += f_mean.astype("<f4").tobytes()
    blob += f_std.astype("<f4").tobytes()
    blob += W1.astype("<f4").tobytes()
    blob += b1.astype("<f4").tobytes()
    blob += W2.astype("<f4").tobytes()
    blob += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* Feature-MLP inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float maxv = -1e9, minv = 1e9;
    for (int i=0;i<64;i++) {
        float v = (float)x[i];
        sum += v; sum2 += v*v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2/64.0f - mean*mean);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;

    // first differences
    float max_ad1 = 0.0f, sum_d1 = 0.0f, sum_d1sq = 0.0f;
    for (int i=0;i<63;i++) {
        float d = (float)x[i+1] - (float)x[i];
        float ad = fabsf(d);
        if (ad > max_ad1) max_ad1 = ad;
        sum_d1 += d;
        sum_d1sq += d*d;
    }
    feat[4] = max_ad1;
    feat[5] = sum_d1 / 63.0f;
    feat[6] = sqrtf(sum_d1sq/63.0f - feat[5]*feat[5]);

    // zero crossings of (x - mean)
    int zc = 0;
    float prev = (float)x[0] - mean;
    for (int i=1;i<64;i++) {
        float cur = (float)x[i] - mean;
        if (prev * cur < 0) zc++;
        prev = cur;
    }
    feat[7] = (float)zc;

    // autocorrelations lag 1..4
    float var = std*std + 1e-6f;
    for (int lag=1; lag<=4; lag++) {
        float num = 0.0f;
        for (int i=0; i<64-lag; i++) {
            num += ((float)x[i] - mean) * ((float)x[i+lag] - mean);
        }
        feat[7+lag] = num / ((64-lag) * var);
    }

    // second differences
    float sum_d2sq = 0.0f, max_ad2 = 0.0f, sum_ad2 = 0.0f;
    for (int i=0;i<62;i++) {
        float d2 = (float)x[i+2] - 2.0f*(float)x[i+1] + (float)x[i];
        float ad2 = fabsf(d2);
        sum_d2sq += d2*d2;
        if (ad2 > max_ad2) max_ad2 = ad2;
        sum_ad2 += ad2;
    }
    feat[12] = sum_d2sq;
    feat[13] = max_ad2;
    feat[14] = sum_ad2 / 62.0f;
    feat[15] = (maxv - minv) / (std + 1e-6f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], hidden = hd[2], C = hd[3];
    if (n_feat != 16 || C != 2) { fprintf(stderr, "unexpected model dims\n"); return 3; }

    // pointer arithmetic
    float *p = (float *)(hd + 4);
    float *f_mean = p; p += n_feat;
    float *f_std  = p; p += n_feat;
    float *W1 = p; p += n_feat * hidden;
    float *b1 = p; p += hidden;
    float *W2 = p; p += hidden * C;
    float *b2 = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], norm[16], h[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j=0;j<16;j++) norm[j] = (feat[j] - f_mean[j]) / f_std[j];
        // hidden layer
        for (int u=0; u<hidden; u++) {
            float sum = b1[u];
            for (int j=0; j<16; j++) sum += norm[j] * W1[j*hidden + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c=0; c<C; c++) {
            float sum = b2[c];
            for (int u=0; u<hidden; u++) sum += h[u] * W2[u*C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```