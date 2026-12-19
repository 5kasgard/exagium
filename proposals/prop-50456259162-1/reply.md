```hypothesis
Family: label-stat-linear. Extract 16 handcrafted statistical features from each 64-byte window (mean, std, max, min, first/second difference stats, zero crossings, moments, autocorrelations, spike fraction) and train a logistic regression. These features directly target the injected anomalies (spike, level shift, frequency change) and should outperform per-byte linear models while staying extremely fast (16 features → 16×2 weights). If dev accuracy does not beat label-linear, the features are insufficiently discriminative for these anomaly types.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEATURES = 16
MAGIC = 0x53544154  # "STAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    # convert to float in approx [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)
    for i in range(n):
        x = X[i]
        # 0: mean
        feats[i,0] = x.mean()
        # 1: std
        feats[i,1] = x.std()
        # 2: max
        feats[i,2] = x.max()
        # 3: min
        feats[i,3] = x.min()
        # first differences
        d1 = x[1:] - x[:-1]
        ad1 = np.abs(d1)
        # 4: mean abs first diff
        feats[i,4] = ad1.mean()
        # 5: max abs first diff
        feats[i,5] = ad1.max()
        # second differences
        d2 = x[2:] - 2*x[1:-1] + x[:-2]
        ad2 = np.abs(d2)
        # 6: mean abs second diff
        feats[i,6] = ad2.mean()
        # 7: max abs second diff
        feats[i,7] = ad2.max()
        # 8: zero crossings of (x - mean)
        xc = x - feats[i,0]
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[i,8] = zc
        # 9: mean of x^2 (energy)
        feats[i,9] = (x*x).mean()
        # 10: mean of x^3
        feats[i,10] = (x*x*x).mean()
        # 11: mean of x^4
        feats[i,11] = (x*x*x*x).mean()
        # autocorrelations
        std = feats[i,1] or 1.0
        # 12: lag1
        feats[i,12] = (x[1:] * x[:-1]).mean() / (std*std)
        # 13: lag2
        feats[i,13] = (x[2:] * x[:-2]).mean() / (std*std)
        # 14: lag3
        feats[i,14] = (x[3:] * x[:-3]).mean() / (std*std)
        # 15: fraction of samples > mean + 2*std
        feats[i,15] = (x > feats[i,0] + 2*std).mean()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # feature extraction
    Z = extract_features(X_bytes)
    # standardize features
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std
    n, k = Z.shape
    assert k == N_FEATURES
    rng = np.random.default_rng(SEED)
    # logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
    out = struct.pack("<3I", MAGIC, N_FEATURES, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (nfeat != 16 || C != 2) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 12 + (long)nfeat * 4 * 2 + (long)nfeat * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *f_mean = (float *)(hd + 3);
    float *f_std = f_mean + nfeat;
    float *W = f_std + nfeat;
    float *b = W + (long)nfeat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float [-4,4]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        // feature extraction
        float mean = 0, std = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) { mean += xf[j]; if (xf[j] > maxv) maxv = xf[j]; if (xf[j] < minv) minv = xf[j]; }
        mean /= 64.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; std += d*d; }
        std = sqrtf(std / 64.0f);
        // first differences
        float mean_ad1 = 0, max_ad1 = 0;
        for (int j = 1; j < 64; j++) { float d = fabsf(xf[j] - xf[j-1]); mean_ad1 += d; if (d > max_ad1) max_ad1 = d; }
        mean_ad1 /= 63.0f;
        // second differences
        float mean_ad2 = 0, max_ad2 = 0;
        for (int j = 2; j < 64; j++) { float d = fabsf(xf[j] - 2*xf[j-1] + xf[j-2]); mean_ad2 += d; if (d > max_ad2) max_ad2 = d; }
        mean_ad2 /= 62.0f;
        // zero crossings
        int zc = 0;
        for (int j = 1; j < 64; j++) if ((xf[j-1] - mean) * (xf[j] - mean) < 0) zc++;
        // moments
        float m2 = 0, m3 = 0, m4 = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j]; m2 += d*d; m3 += d*d*d; m4 += d*d*d*d; }
        m2 /= 64.0f; m3 /= 64.0f; m4 /= 64.0f;
        // autocorrelations
        float ac1 = 0, ac2 = 0, ac3 = 0;
        float var = std*std;
        if (var > 0) {
            for (int j = 1; j < 64; j++) ac1 += xf[j] * xf[j-1];
            for (int j = 2; j < 64; j++) ac2 += xf[j] * xf[j-2];
            for (int j = 3; j < 64; j++) ac3 += xf[j] * xf[j-3];
            ac1 /= (63.0f * var); ac2 /= (62.0f * var); ac3 /= (61.0f * var);
        }
        // spike fraction
        float spike = 0;
        for (int j = 0; j < 64; j++) if (xf[j] > mean + 2*std) spike++;
        spike /= 64.0f;
        // store features
        feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;
        feat[4] = mean_ad1; feat[5] = max_ad1;
        feat[6] = mean_ad2; feat[7] = max_ad2;
        feat[8] = (float)zc;
        feat[9] = m2; feat[10] = m3; feat[11] = m4;
        feat[12] = ac1; feat[13] = ac2; feat[14] = ac3;
        feat[15] = spike;
        // standardize
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        // logits
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int j = 0; j < 16; j++) sum += feat[j] * W[(long)j * 2 + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```