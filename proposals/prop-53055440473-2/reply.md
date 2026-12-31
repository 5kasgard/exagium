```hypothesis
Family: label-statlog. Computes 10 statistical features per 64-byte window (mean, variance, min, max, mean/max absolute first/second differences, zero-crossings, lag-1 autocorrelation) and classifies with a logistic regression. These features directly capture spikes, level shifts, and frequency changes with O(64) work. If dev accuracy does not beat label-linear by ≥0.5%, the feature set is insufficient for this anomaly mix.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C31  # 'STL1'
FEATURE_NAMES = ['mean','var','min','max','mad1','mxd1','mad2','mxd2','zcross','acf1']
F = len(FEATURE_NAMES)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32"""
    n = X_bytes.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    for idx in range(n):
        x = X_bytes[idx].astype(np.float32)
        # basic stats
        mean = x.mean()
        var = x.var()
        feats[idx, 0] = mean
        feats[idx, 1] = var
        feats[idx, 2] = x.min()
        feats[idx, 3] = x.max()
        # first differences
        d1 = np.diff(x)
        ad1 = np.abs(d1)
        feats[idx, 4] = ad1.mean()
        feats[idx, 5] = ad1.max()
        # second differences
        d2 = np.diff(d1)
        ad2 = np.abs(d2)
        feats[idx, 6] = ad2.mean()
        feats[idx, 7] = ad2.max()
        # zero crossings (relative to mean)
        xc = x - mean
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[idx, 8] = float(zc)
        # lag-1 autocorrelation numerator / denominator
        num = (xc[:-1] * xc[1:]).sum()
        den = (xc * xc).sum()
        feats[idx, 9] = num / den if den != 0 else 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64, "This family expects 64-byte windows"
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # feature extraction
    Z = extract_features(X_bytes)  # (n, F)

    # standardize features
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z_std = (Z - mean) / std

    # logistic regression on standardized features
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_std[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # convert to raw feature weights
    W_raw = (W / std.reshape(-1, 1)).astype(np.float32)
    b_raw = (b - (W * (mean / std).reshape(-1, 1)).sum(axis=0)).astype(np.float32)

    # pack weights
    header = struct.pack("<4i", MAGIC, d, F, C)
    body = W_raw.astype("<f4").tobytes() + b_raw.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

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

/* compute 10 features from 64-byte window */
static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    if (var < 0) var = 0; /* numerical */

    float mad1 = 0.0f, mxd1 = 0.0f;
    float mad2 = 0.0f, mxd2 = 0.0f;
    float zcross = 0.0f;
    float acf1_num = 0.0f, acf1_den = 0.0f;
    float prev = (float)x[0] - mean;
    acf1_den += prev * prev;
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i] - mean;
        acf1_den += cur * cur;
        float d1 = cur - prev;
        float ad1 = fabsf(d1);
        mad1 += ad1;
        if (ad1 > mxd1) mxd1 = ad1;
        if (prev * cur < 0) zcross += 1.0f;
        acf1_num += prev * cur;
        if (i < 63) {
            float next = (float)x[i+1] - mean;
            float d2 = next - 2*cur + prev;
            float ad2 = fabsf(d2);
            mad2 += ad2;
            if (ad2 > mxd2) mxd2 = ad2;
        }
        prev = cur;
    }
    feat[0] = mean;
    feat[1] = var;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = mad1 / 63.0f;
    feat[5] = mxd1;
    feat[6] = mad2 / 62.0f;
    feat[7] = mxd2;
    feat[8] = zcross;
    feat[9] = (acf1_den != 0.0f) ? acf1_num / acf1_den : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 10 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[(long)f * C + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```