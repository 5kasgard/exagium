```hypothesis
Family: tsfeat (time-series feature + logistic regression). The 64-byte windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) break smoothness and periodicity. Handcrafted features (mean, std, range, 1st/2nd diff stats, zero-crossings, autocorrelations at lags 1/2/4/8/16, linear trend) capture these deviations in 16 dimensions. A 2-class softmax on standardized features should exceed label-linear's 0.9695 at far lower inference cost (no per-byte tables, ~200 ops/item). Failure: dev accuracy ≤ 0.9695 or instructions > 2000/item.
```
```python
"""tsfeat: time-series feature extractor + 2-class softmax for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x5453464C, nfeat=16, nclass=2, feat_mean[16], feat_std[16], W[16*2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT, NCLASS = 16, 2
MAGIC = 0x5453464C  # "TSFL"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (n, 64) uint8 -> (n, 16) float32
    n = x.shape[0]
    f = x.astype(np.float32)  # 0..255
    feats = np.empty((n, NFEAT), np.float32)
    idx = np.arange(64, dtype=np.float32)
    idx_mean = idx.mean()
    idx_var = ((idx - idx_mean) ** 2).sum()
    for i in range(n):
        s = f[i]
        mu = s.mean()
        centered = s - mu
        var = (centered ** 2).mean()
        std = math.sqrt(var) if var > 0 else 1.0
        # 0: mean, 1: std, 2: range
        feats[i, 0] = mu
        feats[i, 1] = std
        feats[i, 2] = s.max() - s.min()
        # first diff
        d1 = s[1:] - s[:-1]  # 63
        ad1 = np.abs(d1)
        feats[i, 3] = ad1.mean()
        feats[i, 4] = d1.std()
        feats[i, 5] = ad1.max()
        # second diff
        d2 = d1[1:] - d1[:-1]  # 62
        ad2 = np.abs(d2)
        feats[i, 6] = ad2.mean()
        feats[i, 7] = d2.std()
        feats[i, 8] = ad2.max()
        # zero crossings of d1
        feats[i, 9] = ((d1[:-1] * d1[1:]) < 0).sum()
        # autocorrelations
        denom = (centered ** 2).sum()
        if denom == 0:
            ac = 0.0
        for lag, col in [(1, 10), (2, 11), (4, 12), (8, 13), (16, 14)]:
            if denom == 0:
                feats[i, col] = 0.0
            else:
                feats[i, col] = (centered[:-lag] * centered[lag:]).sum() / denom
        # linear trend slope
        feats[i, 15] = ((idx - idx_mean) * centered).sum() / idx_var
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["classes"] == NCLASS and X.shape[1] == 64

    Z = extract_features(X)  # (n, 16)
    n, d = Z.shape
    assert d == NFEAT

    # standardize features on train
    fmean = Z.mean(axis=0)
    fstd = Z.std(axis=0)
    fstd = np.maximum(fstd, 1e-6)
    Zn = ((Z - fmean) / fstd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, NCLASS)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(NCLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, nfeat, nclass, fmean[16], fstd[16], W[16*2], b[2]
    out = struct.pack("<3I", MAGIC, NFEAT, NCLASS)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Computes 16 time-series features per 64-byte window, normalizes, 2-class softmax, outputs class byte. */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x5453464C) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 16 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + (long)nfeat * 4 * 2 + (long)nfeat * nclass * 4 + (long)nclass * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(wb + 12);
    const float *fstd  = fmean + nfeat;
    const float *W     = fstd  + nfeat;
    const float *b     = W     + (long)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], zn[16], logits[2];
    const float idx[64] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63};
    const float idx_mean = 31.5f;
    const float idx_var = 8534.0f;  // sum((i-31.5)^2) for i=0..63

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float centered
        float s[64];
        for (int j = 0; j < 64; j++) s[j] = (float)xi[j];

        // mean, std, range
        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += s[j];
        mu /= 64.0f;
        float var = 0.0f, mn = s[0], mx = s[0];
        for (int j = 0; j < 64; j++) {
            float c = s[j] - mu;
            var += c * c;
            if (s[j] < mn) mn = s[j];
            if (s[j] > mx) mx = s[j];
        }
        var /= 64.0f;
        float std = sqrtf(var > 0 ? var : 1.0f);

        feat[0] = mu;
        feat[1] = std;
        feat[2] = mx - mn;

        // first diff
        float d1[63], ad1_sum = 0.0f, ad1_max = 0.0f, d1_var = 0.0f, d1_mean = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = s[j+1] - s[j];
            d1_mean += d1[j];
            float a = fabsf(d1[j]);
            ad1_sum += a;
            if (a > ad1_max) ad1_max = a;
        }
        d1_mean /= 63.0f;
        for (int j = 0; j < 63; j++) {
            float d = d1[j] - d1_mean;
            d1_var += d * d;
        }
        d1_var /= 63.0f;
        feat[3] = ad1_sum / 63.0f;
        feat[4] = sqrtf(d1_var);
        feat[5] = ad1_max;

        // second diff
        float d2[62], ad2_sum = 0.0f, ad2_max = 0.0f, d2_var = 0.0f, d2_mean = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            d2_mean += d2[j];
            float a = fabsf(d2[j]);
            ad2_sum += a;
            if (a > ad2_max) ad2_max = a;
        }
        d2_mean /= 62.0f;
        for (int j = 0; j < 62; j++) {
            float d = d2[j] - d2_mean;
            d2_var += d * d;
        }
        d2_var /= 62.0f;
        feat[6] = ad2_sum / 62.0f;
        feat[7] = sqrtf(d2_var);
        feat[8] = ad2_max;

        // zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[9] = (float)zc;

        // autocorrelations
        float centered[64];
        for (int j = 0; j < 64; j++) centered[j] = s[j] - mu;
        float denom = var * 64.0f;  // sum of squares
        int lags[5] = {1,2,4,8,16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += centered[j] * centered[j+lag];
            feat[10 + li] = (denom > 0) ? num / denom : 0.0f;
        }

        // linear trend slope
        float num = 0.0f;
        for (int j = 0; j < 64; j++) num += (idx[j] - idx_mean) * centered[j];
        feat[15] = num / idx_var;

        // normalize
        for (int j = 0; j < 16; j++) zn[j] = (feat[j] - fmean[j]) / fstd[j];

        // softmax
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < 16; j++) {
            logits[0] += zn[j] * W[j * 2 + 0];
            logits[1] += zn[j] * W[j * 2 + 1];
        }
        // argmax (numerically stable)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```