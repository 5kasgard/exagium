```hypothesis
Family: label-feat (handcrafted statistical features + logistic regression).
Why: The anomalies (spikes, level shifts, frequency changes) produce strong signatures in simple statistics (max diff, autocorrelation, zero crossings, etc.). A small set of 20 features captures these, and a linear classifier on normalized features should separate classes better than per-byte linear models while keeping inference extremely fast (O(64) feature extraction + 40 multiply-adds).
Failure signal: If dev accuracy does not exceed label-linear by at least 1% or if inference cost per item exceeds label-linear by more than 20%.
```

```python
"""label-feat: statistical features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NFEAT = 20
CLASSES = 2
MAGIC = 0x46454154  # 'FEAT' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(bytes_64: np.ndarray) -> np.ndarray:
    """bytes_64: uint8[64] -> float32[NFEAT]"""
    # inverse quantization: (x+4)/8*255 -> x = byte/255*8 - 4
    x = (bytes_64.astype(np.float32) / 255.0) * 8.0 - 4.0
    n = len(x)
    feats = np.zeros(NFEAT, dtype=np.float32)

    # 0: mean
    mean = x.mean()
    feats[0] = mean
    # 1: variance
    var = ((x - mean) ** 2).mean()
    feats[1] = var
    std = math.sqrt(var + 1e-8)
    # 2: max
    feats[2] = x.max()
    # 3: min
    feats[3] = x.min()
    # first and second differences
    diff1 = x[1:] - x[:-1]
    diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
    # 4: max absolute first difference
    feats[4] = np.abs(diff1).max()
    # 5: max absolute second difference
    feats[5] = np.abs(diff2).max()
    # 6: mean first difference
    feats[6] = diff1.mean()
    # 7: mean second difference
    feats[7] = diff2.mean()
    # autocorrelations
    xc = x - mean
    denom = (xc * xc).sum() + 1e-8
    for lag, idx in enumerate([8, 9, 10, 11], start=1):
        if lag < n:
            feats[idx] = (xc[:-lag] * xc[lag:]).sum() / denom
        else:
            feats[idx] = 0.0
    # 12: zero crossing rate (after subtracting mean)
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    feats[12] = zc / (n - 1)
    # 13: skewness
    feats[13] = ((xc / std) ** 3).mean()
    # 14: kurtosis (excess)
    feats[14] = ((xc / std) ** 4).mean() - 3.0
    # 15: peak count (local maxima above mean + 0.5*std)
    thr = mean + 0.5 * std
    peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] > thr)).sum()
    feats[15] = float(peaks)
    # 16: max run length of equal bytes
    max_run = 1
    cur_run = 1
    for i in range(1, n):
        if bytes_64[i] == bytes_64[i - 1]:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    feats[16] = float(max_run)
    # 17: entropy of byte values
    hist, _ = np.histogram(bytes_64, bins=256, range=(0, 256), density=False)
    p = hist[hist > 0] / n
    feats[17] = float(-(p * np.log(p)).sum())
    # 18: energy of first difference
    feats[18] = float((diff1 ** 2).sum())
    # 19: energy of second difference
    feats[19] = float((diff2 ** 2).sum())
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # compute features for all samples
    feats = np.zeros((n, NFEAT), dtype=np.float32)
    for i in range(n):
        feats[i] = compute_features(X_bytes[i])

    # normalize features (mean, std per feature)
    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std[f_std == 0] = 1.0
    feats_norm = (feats - f_mean) / f_std

    # logistic regression (2-class softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((NFEAT, CLASSES), dtype=np.float32)
    b = np.zeros(CLASSES, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = feats_norm[idx]
            yb = y[idx]
            logits = Xb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_W = (Xb.T @ probs) / len(yb) + L2 * W
            grad_b = probs.sum(axis=0) / len(yb)
            t += 1
            # Adam update
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # write weights.bin
    # format: magic (uint32), n_features (int32), then for each feature: mean (float32), std (float32)
    # then W (n_features * CLASSES float32), then b (CLASSES float32)
    out = struct.pack("<2I", MAGIC, NFEAT)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-feat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NFEAT 20
#define CLASSES 2
#define MAGIC 0x46454154u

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

/* Compute the 20 features from 64 bytes. */
static void compute_features(const unsigned char *bytes64, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes64[i] / 255.0f) * 8.0f - 4.0f;
    }
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    feat[0] = mean;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    feat[1] = var;
    float std = sqrtf(var + 1e-8f);

    float maxv = x[0], minv = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    feat[2] = maxv;
    feat[3] = minv;

    float diff1[63], diff2[62];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    for (int i = 0; i < 62; i++) diff2[i] = x[i+2] - 2.0f*x[i+1] + x[i];

    float max_abs_diff1 = 0.0f, max_abs_diff2 = 0.0f;
    float mean_diff1 = 0.0f, mean_diff2 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(diff1[i]);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
        mean_diff1 += diff1[i];
    }
    mean_diff1 /= 63.0f;
    for (int i = 0; i < 62; i++) {
        float ad = fabsf(diff2[i]);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
        mean_diff2 += diff2[i];
    }
    mean_diff2 /= 62.0f;
    feat[4] = max_abs_diff1;
    feat[5] = max_abs_diff2;
    feat[6] = mean_diff1;
    feat[7] = mean_diff2;

    /* autocorrelations lag 1..4 */
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    denom += 1e-8f;
    for (int lag = 1; lag <= 4; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += xc[i] * xc[i+lag];
        feat[7 + lag] = num / denom;
    }

    /* zero crossing rate */
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0.0f) zc++;
    feat[12] = zc / 63.0f;

    /* skewness and kurtosis */
    float skew = 0.0f, kurt = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = xc[i] / std;
        skew += z * z * z;
        kurt += z * z * z * z;
    }
    feat[13] = skew / 64.0f;
    feat[14] = kurt / 64.0f - 3.0f;

    /* peak count: local maxima above mean + 0.5*std */
    float thr = mean + 0.5f * std;
    int peaks = 0;
    for (int i = 1; i < 63; i++) {
        if (x[i] > x[i-1] && x[i] > x[i+1] && x[i] > thr) peaks++;
    }
    feat[15] = (float)peaks;

    /* max run length of equal bytes */
    int max_run = 1, cur_run = 1;
    for (int i = 1; i < 64; i++) {
        if (bytes64[i] == bytes64[i-1]) {
            cur_run++;
            if (cur_run > max_run) max_run = cur_run;
        } else cur_run = 1;
    }
    feat[16] = (float)max_run;

    /* entropy of byte values */
    int hist[256] = {0};
    for (int i = 0; i < 64; i++) hist[bytes64[i]]++;
    float entropy = 0.0f;
    for (int i = 0; i < 256; i++) {
        if (hist[i] > 0) {
            float p = hist[i] / 64.0f;
            entropy -= p * logf(p);
        }
    }
    feat[17] = entropy;

    /* energy of first and second differences */
    float energy1 = 0.0f, energy2 = 0.0f;
    for (int i = 0; i < 63; i++) energy1 += diff1[i] * diff1[i];
    for (int i = 0; i < 62; i++) energy2 += diff2[i] * diff2[i];
    feat[18] = energy1;
    feat[19] = energy2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != MAGIC) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = (int)hdr[1];
    if (nfeat != NFEAT) { fprintf(stderr, "feature count mismatch\n"); return 3; }
    size_t expected = 8 + (size_t)NFEAT * 2 * 4 + (size_t)NFEAT * CLASSES * 4 + (size_t)CLASSES * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(wb + 8);
    const float *f_std = f_mean + NFEAT;
    const float *W = f_std + NFEAT;
    const float *b = W + (size_t)NFEAT * CLASSES;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[NFEAT], feat_norm[NFEAT], logits[CLASSES];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < NFEAT; j++) {
            feat_norm[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        for (int c = 0; c < CLASSES; c++) {
            float sum = b[c];
            for (int j = 0; j < NFEAT; j++) sum += feat_norm[j] * W[(size_t)j * CLASSES + c];
            logits[c] = sum;
        }
        /* softmax argmax */
        float max_logit = logits[0];
        for (int c = 1; c < CLASSES; c++) if (logits[c] > max_logit) max_logit = logits[c];
        int best = 0;
        for (int c = 1; c < CLASSES; c++) if (logits[c] > logits[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```