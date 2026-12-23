```hypothesis
Family: label-feat-linear. Handcrafted time-series features (mean, std, zero-crossings, autocorr, spike/level/frequency change scores) fed to a linear classifier. Should capture anomaly types (spike, level shift, frequency change) better than per-byte linear model. If dev accuracy does not exceed label-linear, the features are insufficient or the linear decision boundary is too simple.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # "FEL1"
NFEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8[64]
    xf = x.astype(np.float32)
    # dequantize roughly: (byte/255)*8 - 4
    xs = xf / 255.0 * 8.0 - 4.0
    feats = np.zeros(NFEAT, np.float32)
    # 0 mean
    feats[0] = xs.mean()
    # 1 std
    feats[1] = xs.std()
    # 2 min
    feats[2] = xs.min()
    # 3 max
    feats[3] = xs.max()
    # 4 range
    feats[4] = feats[3] - feats[2]
    # 5 mean absolute deviation
    feats[5] = np.abs(xs - feats[0]).mean()
    # 6 zero crossings (after centering)
    xc = xs - feats[0]
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    feats[6] = zc
    # 7 autocorr lag 1
    if feats[1] > 1e-6:
        feats[7] = np.corrcoef(xs[:-1], xs[1:])[0,1]
    else:
        feats[7] = 0.0
    # 8 autocorr lag 2
    if feats[1] > 1e-6 and len(xs) > 2:
        feats[8] = np.corrcoef(xs[:-2], xs[2:])[0,1]
    else:
        feats[8] = 0.0
    # 9 diff energy
    feats[9] = np.sum((xs[1:] - xs[:-1])**2)
    # 10 spike score: max |x[i] - median(x[i-2:i+3])|
    spike = 0.0
    for i in range(64):
        lo = max(0, i-2)
        hi = min(64, i+3)
        med = np.median(xs[lo:hi])
        dev = abs(xs[i] - med)
        if dev > spike:
            spike = dev
    feats[10] = spike
    # 11 level shift: mean first half - mean second half
    feats[11] = xs[:32].mean() - xs[32:].mean()
    # 12 freq change: zero crossings first half - second half
    xc1 = xs[:32] - xs[:32].mean()
    xc2 = xs[32:] - xs[32:].mean()
    zc1 = ((xc1[:-1] * xc1[1:]) < 0).sum()
    zc2 = ((xc2[:-1] * xc2[1:]) < 0).sum()
    feats[12] = zc1 - zc2
    # 13 kurtosis
    if feats[1] > 1e-6:
        feats[13] = np.mean(((xs - feats[0]) / feats[1])**4) - 3.0
    else:
        feats[13] = 0.0
    # 14 skewness
    if feats[1] > 1e-6:
        feats[14] = np.mean(((xs - feats[0]) / feats[1])**3)
    else:
        feats[14] = 0.0
    # 15 robust range: 90th - 10th percentile
    feats[15] = np.percentile(xs, 90) - np.percentile(xs, 10)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # compute features
    X = np.zeros((n, NFEAT), np.float32)
    for i in range(n):
        X[i] = compute_features(X_bytes[i])
    # standardize
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    # linear model
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, C)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    float xs[64];
    for (int i = 0; i < 64; i++) xs[i] = x[i] / 255.0f * 8.0f - 4.0f;
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xs[i];
    mean /= 64.0f;
    float var = 0.0f, minv = xs[0], maxv = xs[0];
    for (int i = 0; i < 64; i++) {
        float d = xs[i] - mean;
        var += d * d;
        if (xs[i] < minv) minv = xs[i];
        if (xs[i] > maxv) maxv = xs[i];
    }
    float std = sqrtf(var / 64.0f);
    if (std < 1e-6f) std = 1.0f;
    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;
    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf(xs[i] - mean);
    feat[5] = mad / 64.0f;
    int zc = 0;
    for (int i = 0; i < 63; i++) if ((xs[i] - mean) * (xs[i+1] - mean) < 0) zc++;
    feat[6] = (float)zc;
    float ac1 = 0.0f, ac2 = 0.0f;
    if (std > 1e-6f) {
        for (int i = 0; i < 63; i++) ac1 += (xs[i] - mean) * (xs[i+1] - mean);
        ac1 /= (63.0f * var);
        for (int i = 0; i < 62; i++) ac2 += (xs[i] - mean) * (xs[i+2] - mean);
        ac2 /= (62.0f * var);
    }
    feat[7] = ac1;
    feat[8] = ac2;
    float diff_energy = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = xs[i+1] - xs[i];
        diff_energy += d * d;
    }
    feat[9] = diff_energy;
    float spike = 0.0f;
    for (int i = 0; i < 64; i++) {
        int lo = i-2; if (lo < 0) lo = 0;
        int hi = i+3; if (hi > 64) hi = 64;
        float window[5]; int wn = 0;
        for (int j = lo; j < hi; j++) window[wn++] = xs[j];
        for (int a = 0; a < wn-1; a++)
            for (int b = a+1; b < wn; b++)
                if (window[a] > window[b]) { float t = window[a]; window[a] = window[b]; window[b] = t; }
        float med = window[wn/2];
        float dev = fabsf(xs[i] - med);
        if (dev > spike) spike = dev;
    }
    feat[10] = spike;
    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < 32; i++) mean1 += xs[i];
    for (int i = 32; i < 64; i++) mean2 += xs[i];
    mean1 /= 32.0f; mean2 /= 32.0f;
    feat[11] = mean1 - mean2;
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i < 31; i++) if ((xs[i] - mean1) * (xs[i+1] - mean1) < 0) zc1++;
    for (int i = 32; i < 63; i++) if ((xs[i] - mean2) * (xs[i+1] - mean2) < 0) zc2++;
    feat[12] = (float)zc1 - (float)zc2;
    float kurt = 0.0f, skew = 0.0f;
    if (std > 1e-6f) {
        for (int i = 0; i < 64; i++) {
            float z = (xs[i] - mean) / std;
            float z2 = z * z;
            skew += z * z2;
            kurt += z2 * z2;
        }
        skew /= 64.0f;
        kurt = kurt / 64.0f - 3.0f;
    }
    feat[13] = kurt;
    feat[14] = skew;
    float sorted[64];
    memcpy(sorted, xs, sizeof(sorted));
    for (int i = 0; i < 63; i++)
        for (int j = i+1; j < 64; j++)
            if (sorted[i] > sorted[j]) { float t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    feat[15] = sorted[57] - sorted[6]; // 90th - 10th percentile (approx)
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int NFEAT = hd[1], C = hd[2];
    long expected = 12L + (long)NFEAT * 4 * 2 + (long)NFEAT * C * 4 + (long)C * 4;
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + NFEAT;
    const float *W = sd + NFEAT;
    const float *b = W + (long)NFEAT * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * NFEAT);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int f = 0; f < NFEAT; f++) feat[f] = (feat[f] - mu[f]) / sd[f];
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < NFEAT; f++) {
            float xf = feat[f];
            for (int c = 0; c < C; c++) scores[c] += xf * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```