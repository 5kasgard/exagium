```hypothesis
Anomaly windows manifest as distinct statistical deviations (spikes, level shifts, frequency changes) that are more easily captured by a small set of handcrafted time-series features than by a per-byte linear model. A logistic regression on 10 robust statistics (mean, std, range, half-window mean diff, max/mean absolute first/second differences, zero-crossing rate) should detect these patterns with higher accuracy than label-linear while adding negligible CPU cost (only a few dozen floating-point operations per window). If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient for this anomaly type.
```

```python
"""label-statlog: logistic regression on handcrafted time-series features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x53544C47, int32 nfeat=10, nclass=2;
float32 mean[10], std[10], weight[10*2], bias[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT, NCLASS = 10, 2
MAGIC = 0x53544C47  # 'STLG'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8[64]
    xf = x.astype(np.float32)
    f = np.empty(NFEAT, np.float32)
    f[0] = xf.mean()
    f[1] = xf.std()
    f[2] = xf.max()
    f[3] = xf.min()
    f[4] = f[2] - f[3]
    f[5] = xf[:32].mean() - xf[32:].mean()
    diff1 = np.abs(xf[1:] - xf[:-1])
    f[6] = diff1.max()
    f[7] = diff1.mean()
    diff2 = np.abs(xf[2:] - 2*xf[1:-1] + xf[:-2])
    f[8] = diff2.max()
    # zero-crossing rate of first diff
    d1 = xf[1:] - xf[:-1]
    zc = ((d1[1:] * d1[:-1]) < 0).sum()
    f[9] = zc / 62.0
    return f

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # compute features for all samples
    X_feat = np.zeros((n, NFEAT), np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_bytes[i])

    # normalize features
    mean = X_feat.mean(axis=0)
    std = X_feat.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_feat - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, NCLASS)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(NCLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_norm[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<3i", MAGIC, NFEAT, NCLASS)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statlog inference: ./infer weights.bin in.rec N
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

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f, sum2 = 0.0f;
    float maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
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
    feat[4] = maxv - minv;

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += xf[i];
    for (int i = 32; i < 64; i++) sum_second += xf[i];
    feat[5] = sum_first/32.0f - sum_second/32.0f;

    float max_diff1 = 0.0f, sum_diff1 = 0.0f;
    float d1[63];
    for (int i = 1; i < 64; i++) {
        float d = fabsf(xf[i] - xf[i-1]);
        d1[i-1] = xf[i] - xf[i-1];
        if (d > max_diff1) max_diff1 = d;
        sum_diff1 += d;
    }
    feat[6] = max_diff1;
    feat[7] = sum_diff1 / 63.0f;

    float max_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d = fabsf(xf[i] - 2.0f*xf[i-1] + xf[i-2]);
        if (d > max_diff2) max_diff2 = d;
    }
    feat[8] = max_diff2;

    int zc = 0;
    for (int i = 1; i < 63; i++) {
        if (d1[i] * d1[i-1] < 0.0f) zc++;
    }
    feat[9] = zc / 62.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544C47 || hd[1] != 10 || hd[2] != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    long expected = 12 + 4L * (nfeat * 2 + nfeat * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 3);
    float *std = mean + nfeat;
    float *W = std + nfeat;
    float *b = W + (long)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int f = 0; f < 10; f++) {
                float norm = (feat[f] - mean[f]) / std[f];
                s += norm * W[f * 2 + c];
            }
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```