```hypothesis
Family: anomfeat (handcrafted anomaly features + logistic regression).
Why: The signal is a 64-sample noisy sinusoid; anomalies are spikes, level shifts, or frequency changes. Handcrafted features (max 1st/2nd diff, half-window mean diff, zero-crossings, autocorrelations, moments, linear slope) directly target these distortions. A linear model on 16 standardized features is extremely fast at inference (O(16) FLOPs) and should surpass label-linear (0.9695) by capturing temporal structure.
Failure mode: If features are redundant or miss the anomaly signature, accuracy will not beat label-linear.
```

```python
"""anomfeat: handcrafted time-series features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x414E4F46, n_feat (int32), means[n_feat], stds[n_feat], weights[n_feat], bias (all float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"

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
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: max
    f[:, 2] = x.max(axis=1)
    # 3: min
    f[:, 3] = x.min(axis=1)
    # 4: max abs 1st diff
    d1 = np.abs(np.diff(x, axis=1))
    f[:, 4] = d1.max(axis=1)
    # 5: mean first half - mean second half
    f[:, 5] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 6: zero-crossing rate (on demeaned)
    xc = x - x.mean(axis=1, keepdims=True)
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    f[:, 6] = zc / 63.0
    # 7,8,9: autocorr lag 1,2,4
    for idx, lag in enumerate([1, 2, 4]):
        num = (xc[:, lag:] * xc[:, :-lag]).sum(axis=1)
        den = (xc * xc).sum(axis=1) + 1e-8
        f[:, 7 + idx] = num / den
    # 10: skewness, 11: kurtosis
    std = f[:, 1] + 1e-8
    xc3 = xc ** 3
    xc4 = xc ** 4
    f[:, 10] = xc3.mean(axis=1) / (std ** 3)
    f[:, 11] = xc4.mean(axis=1) / (std ** 4) - 3.0
    # 12: max abs 2nd diff
    d2 = np.abs(np.diff(x, n=2, axis=1))
    f[:, 12] = d2.max(axis=1)
    # 13: mean abs 1st diff
    f[:, 13] = d1.mean(axis=1)
    # 14: mean abs 2nd diff
    f[:, 14] = d2.mean(axis=1)
    # 15: linear slope (time 0..63)
    t = np.arange(64, dtype=np.float32)
    t -= t.mean()
    f[:, 15] = (xc * t).sum(axis=1) / (t @ t)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    F = compute_features(X)
    rng = np.random.default_rng(SEED)
    # standardize
    mu = F.mean(axis=0)
    sd = F.std(axis=0) + 1e-8
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    # logistic regression weights (k,) and bias
    W = np.zeros(k, np.float32)
    b = np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max()
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum()
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum()
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<2i", MAGIC, k)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anomfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    float sum = 0.0f, sum2 = 0.0f;
    float maxv = x[0], minv = x[0];
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean * mean);
    if (std < 1e-6f) std = 1e-6f;
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;

    float max_d1 = 0.0f, sum_d1 = 0.0f, max_d2 = 0.0f, sum_d2 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf((float)x[i] - (float)x[i - 1]);
        if (d > max_d1) max_d1 = d;
        sum_d1 += d;
    }
    for (int i = 2; i < 64; i++) {
        float d = fabsf((float)x[i] - 2.0f * (float)x[i - 1] + (float)x[i - 2]);
        if (d > max_d2) max_d2 = d;
        sum_d2 += d;
    }
    feat[4] = max_d1;
    feat[13] = sum_d1 / 63.0f;
    feat[12] = max_d2;
    feat[14] = sum_d2 / 62.0f;

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += (float)x[i];
    for (int i = 32; i < 64; i++) sum_second += (float)x[i];
    feat[5] = sum_first / 32.0f - sum_second / 32.0f;

    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = (float)x[i] - mean;

    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i + 1] < 0.0f) zc++;
    feat[6] = zc / 63.0f;

    float den = 0.0f;
    for (int i = 0; i < 64; i++) den += xc[i] * xc[i];
    den += 1e-8f;
    for (int idx = 0; idx < 3; idx++) {
        int lag = (idx == 0) ? 1 : (idx == 1 ? 2 : 4);
        float num = 0.0f;
        for (int i = lag; i < 64; i++) num += xc[i] * xc[i - lag];
        feat[7 + idx] = num / den;
    }

    float sum3 = 0.0f, sum4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = xc[i];
        sum3 += v * v * v;
        sum4 += v * v * v * v;
    }
    feat[10] = sum3 / 64.0f / (std * std * std);
    feat[11] = sum4 / 64.0f / (std * std * std * std) - 3.0f;

    float t_sum = 0.0f, tx_sum = 0.0f;
    for (int i = 0; i < 64; i++) {
        float t = (float)i - 31.5f;
        t_sum += t * t;
        tx_sum += xc[i] * t;
    }
    feat[15] = tx_sum / t_sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int k = hd[1];
    if (k != 16) { fprintf(stderr, "bad n_feat\n"); return 3; }
    long expected = 8L + 4L * k * 3 + 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + k;
    const float *W  = sd + k;
    const float *b  = (const float *)(W + k);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 16; j++) z[j] = (feat[j] - mu[j]) / sd[j];
        float score = b[0];
        for (int j = 0; j < 16; j++) score += z[j] * W[j];
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```