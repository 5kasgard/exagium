```hypothesis
Family: label-feat-linear. Compute 10 hand-crafted temporal features (mean, std, range, max|diff|, mean|diff|, zero-crossings, autocorr lags 1-4) from each 64-byte window, then train a logistic regression (same Adam recipe as label-linear). Anomalies (spike/level-shift/freq-change) manifest strongly in these statistics, so a linear model on features should outperform raw-byte linear while being ~6x faster (10 features vs 64 bytes, no per-byte tables).
```
```python
"""label-feat-linear: 10 statistical features + logistic regression (Adam).
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 10
MAGIC = 0x46454C31  # "FEL1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std
    f[:, 2] = x.max(axis=1) - x.min(axis=1)        # range
    diff = np.diff(x, axis=1)
    adiff = np.abs(diff)
    f[:, 3] = adiff.max(axis=1)                    # max |diff|
    f[:, 4] = adiff.mean(axis=1)                   # mean |diff|
    # zero crossings of diff (sign changes)
    s = np.sign(diff)
    f[:, 5] = (s[:, 1:] * s[:, :-1] < 0).sum(axis=1)
    # autocorr lags 1-4
    for lag in range(1, 5):
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        mu1 = x1.mean(axis=1, keepdims=True)
        mu2 = x2.mean(axis=1, keepdims=True)
        num = ((x1 - mu1) * (x2 - mu2)).sum(axis=1)
        den = np.sqrt(((x1 - mu1)**2).sum(axis=1) * ((x2 - mu2)**2).sum(axis=1))
        f[:, 5 + lag] = np.where(den > 0, num / den, 0.0)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_features(X)
    # normalize features
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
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
    # pack weights: magic, n_feat, C, mu[10], sd[10], W[10*C], b[C]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Computes 10 features per 64-byte window, normalizes, linear score, argmax. */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t*)wb;
    if (hdr[0] != 0x46454C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hdr[1], C = hdr[2];
    if (n_feat != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L*n_feat*2 + 4L*n_feat*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mu = (float*)(hdr + 3);
    float *sd = mu + n_feat;
    float *W = sd + n_feat;
    float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* compute features */
        float sum = 0, sum2 = 0, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        feat[0] = mean;
        feat[1] = sqrtf(sum2/64.0f - mean*mean);
        feat[2] = maxv - minv;

        float max_adiff = 0, sum_adiff = 0, prev = xi[0];
        int zc = 0;
        float diff_prev = 0;
        for (int j = 1; j < 64; j++) {
            float d = xi[j] - prev;
            float ad = fabsf(d);
            if (ad > max_adiff) max_adiff = ad;
            sum_adiff += ad;
            if (j > 1 && d * diff_prev < 0) zc++;
            diff_prev = d;
            prev = xi[j];
        }
        feat[3] = max_adiff;
        feat[4] = sum_adiff / 63.0f;
        feat[5] = (float)zc;

        /* autocorr lags 1-4 */
        for (int lag = 1; lag <= 4; lag++) {
            float num = 0, den1 = 0, den2 = 0;
            for (int j = 0; j < 64 - lag; j++) {
                float d1 = xi[j] - mean;
                float d2 = xi[j+lag] - mean;
                num += d1 * d2;
                den1 += d1 * d1;
                den2 += d2 * d2;
            }
            feat[5+lag] = (den1>0 && den2>0) ? num / sqrtf(den1*den2) : 0.0f;
        }

        /* normalize and score */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float nf = (feat[f] - mu[f]) / sd[f];
            for (int c = 0; c < C; c++) score[c] += nf * W[f*C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```