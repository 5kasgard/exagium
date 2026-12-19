```hypothesis
Family: label-statlog (statistical logistic regression). Anomalies (spike, level shift, frequency change) alter global statistics of the 64-sample window more detectably than individual byte values. A logistic regression on 15 handcrafted statistics (mean, std, min, max, skew, kurtosis, lag-1 autocorr, spike counts, diff stats, zero-crossings) should exceed label-linear accuracy while using ~15× fewer multiply-adds per item. Failure: dev accuracy ≤ label-linear.
```

```python
"""label-statlog: logistic regression on handcrafted window statistics.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5354414C  # "STAL"
NFEAT = 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, NFEAT) float32"""
    n = X_bytes.shape[0]
    # convert to approximate original float: x = (byte/255)*8 - 4
    x = X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0
    feats = np.zeros((n, NFEAT), np.float32)
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        sd = xi.std()
        if sd == 0:
            sd = 1.0
        diff = xi[1:] - xi[:-1]          # 63
        diff2 = xi[2:] - 2*xi[1:-1] + xi[:-2]  # 62
        z = (xi - mu) / sd
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = xi.min()
        feats[i, 3] = xi.max()
        feats[i, 4] = (z**3).mean()      # skewness
        feats[i, 5] = (z**4).mean() - 3  # excess kurtosis
        feats[i, 6] = (z[:-1] * z[1:]).mean()  # lag-1 autocorr
        feats[i, 7] = np.sum(xi > mu + 3*sd)
        feats[i, 8] = np.sum(xi < mu - 3*sd)
        feats[i, 9] = diff.mean()
        feats[i,10] = diff.std()
        feats[i,11] = np.abs(diff).max()
        feats[i,12] = np.sum((xi[:-1] - mu) * (xi[1:] - mu) < 0)  # zero crossings
        feats[i,13] = diff2.mean()
        feats[i,14] = diff2.std()
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X_bytes)
    n, d = Z.shape
    assert d == NFEAT

    # z-score features on training set
    f_mu = Z.mean(axis=0)
    f_sd = Z.std(axis=0)
    f_sd[f_sd == 0] = 1.0
    Z = (Z - f_mu) / f_sd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            S -= S.max(axis=1, keepdims=True)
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

    # pack weights: magic, NFEAT, C; then f_mu, f_sd, W, b (all float32 little-endian)
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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

/* compute 15 features from 64-byte window (exact match to train.py) */
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = bytes[i] / 255.0f * 8.0f - 4.0f;

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mu = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mu; var += d * d; }
    float sd = sqrtf(var / 64.0f);
    if (sd == 0.0f) sd = 1.0f;

    float min = x[0], max = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < min) min = x[i]; if (x[i] > max) max = x[i]; }

    float skew = 0.0f, kurt = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = (x[i] - mu) / sd;
        float z2 = z * z;
        skew += z2 * z;
        kurt += z2 * z2;
    }
    skew /= 64.0f;
    kurt = kurt / 64.0f - 3.0f;

    float ac1 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += (x[i] - mu) * (x[i+1] - mu);
    ac1 /= (63.0f * sd * sd);

    int spike_up = 0, spike_down = 0;
    float thr_up = mu + 3.0f * sd, thr_down = mu - 3.0f * sd;
    for (int i = 0; i < 64; i++) {
        if (x[i] > thr_up) spike_up++;
        if (x[i] < thr_down) spike_down++;
    }

    float diff[63], diff2[62];
    for (int i = 0; i < 63; i++) diff[i] = x[i+1] - x[i];
    for (int i = 0; i < 62; i++) diff2[i] = x[i+2] - 2.0f*x[i+1] + x[i];

    float mean_diff = 0.0f, std_diff = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean_diff += diff[i];
        float ad = fabsf(diff[i]);
        if (ad > max_abs_diff) max_abs_diff = ad;
    }
    mean_diff /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff[i] - mean_diff;
        std_diff += d * d;
    }
    std_diff = sqrtf(std_diff / 63.0f);

    int zero_cross = 0;
    for (int i = 0; i < 63; i++)
        if ((x[i] - mu) * (x[i+1] - mu) < 0.0f) zero_cross++;

    float mean_diff2 = 0.0f, std_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_diff2 += diff2[i];
    mean_diff2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i] - mean_diff2;
        std_diff2 += d * d;
    }
    std_diff2 = sqrtf(std_diff2 / 62.0f);

    feat[0] = mu;          feat[1] = sd;           feat[2] = min;          feat[3] = max;
    feat[4] = skew;        feat[5] = kurt;         feat[6] = ac1;
    feat[7] = (float)spike_up; feat[8] = (float)spike_down;
    feat[9] = mean_diff;   feat[10] = std_diff;    feat[11] = max_abs_diff;
    feat[12] = (float)zero_cross;
    feat[13] = mean_diff2; feat[14] = std_diff2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x5354414C) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 15 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mu = (const float *)(hd + 3);
    const float *f_sd = f_mu + F;
    const float *W = f_sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15], z[15], logit[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) z[j] = (feat[j] - f_mu[j]) / f_sd[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += z[j] * W[(long)j * C + c];
            logit[c] = sum;
        }
        /* softmax argmax */
        float maxl = logit[0];
        if (logit[1] > maxl) maxl = logit[1];
        float p0 = expf(logit[0] - maxl), p1 = expf(logit[1] - maxl);
        unsigned char best = (p1 > p0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```