```hypothesis
Family: label-tsfeat (time-series features + linear). The 64-byte windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) manifest in temporal statistics (derivatives, autocorrelation, local mean/std) that a raw linear model on bytes cannot capture without massive data. Hand-crafted features (20 stats: mean/std/min/max of signal, 1st/2nd diff, autocorr lags 1-2, zero-crossings, half-window splits) make anomalies linearly separable. A linear head on these features should beat label-linear on dev accuracy with similar inference cost (64-byte scan + 20-dot-product). Failure: dev accuracy ≤ label-linear.
```

```python
"""label-tsfeat: time-series feature extraction + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (20): mean,std,min,max of x; mean,std,max,min of diff; max|diff|; mean,std,max|diff2|;
autocorr lag1,lag2; zero-cross rate of diff; mean diff^2; mean first32, mean last32, std first32, std last32.
Linear head: logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100,ceil(600000/n))).
Weights format: magic 0x54534654, d=64, F=20, C=2; float32 feat_mean[F], feat_std[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534654  # "TSFT"
D = 64
F = 20
C = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feat = np.zeros((n, F), dtype=np.float32)

    # 0-3: mean, std, min, max of x
    feat[:, 0] = x.mean(axis=1)
    feat[:, 1] = x.std(axis=1)
    feat[:, 2] = x.min(axis=1)
    feat[:, 3] = x.max(axis=1)

    # diff
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 4-7: mean, std, max, min of diff
    feat[:, 4] = diff.mean(axis=1)
    feat[:, 5] = diff.std(axis=1)
    feat[:, 6] = diff.max(axis=1)
    feat[:, 7] = diff.min(axis=1)
    # 8: max |diff|
    feat[:, 8] = np.abs(diff).max(axis=1)

    # diff2
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    # 9-11: mean, std, max |diff2|
    feat[:, 9] = diff2.mean(axis=1)
    feat[:, 10] = diff2.std(axis=1)
    feat[:, 11] = np.abs(diff2).max(axis=1)

    # autocorr lag 1, 2
    xc = x - x.mean(axis=1, keepdims=True)
    denom = (xc * xc).sum(axis=1) + 1e-8
    feat[:, 12] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / denom
    feat[:, 13] = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / denom

    # 14: zero-crossing rate of diff
    feat[:, 14] = ((diff[:, :-1] * diff[:, 1:]) < 0).sum(axis=1) / 62.0

    # 15: mean diff^2 (high-freq energy)
    feat[:, 15] = (diff * diff).mean(axis=1)

    # 16-19: half-window stats
    half = 32
    x1 = x[:, :half]
    x2 = x[:, half:]
    feat[:, 16] = x1.mean(axis=1)
    feat[:, 17] = x2.mean(axis=1)
    feat[:, 18] = x1.std(axis=1)
    feat[:, 19] = x2.std(axis=1)

    return feat


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    Z = extract_features(X)  # (n, F)

    # normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, F, C; feat_mean[F], feat_std[F], W[F][C], b[C]
    out = struct.pack("<4i", MAGIC, D, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic 0x54534654, d=64, F=20, C=2; float32 feat_mean[F], feat_std[F], W[F][C], b[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 20 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0-3: mean, std, min, max
        float sum = 0, sum2 = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) { sum += xf[j]; sum2 += xf[j]*xf[j]; if (xf[j] < mn) mn = xf[j]; if (xf[j] > mx) mx = xf[j]; }
        float mean = sum / 64.0f;
        feat[0] = mean;
        feat[1] = sqrtf(sum2/64.0f - mean*mean);
        feat[2] = mn;
        feat[3] = mx;

        // diff
        float diff[63];
        for (int j = 0; j < 63; j++) diff[j] = xf[j+1] - xf[j];
        // 4-7: mean, std, max, min of diff
        float dsum = 0, dsum2 = 0, dmn = 1e9, dmx = -1e9;
        for (int j = 0; j < 63; j++) { dsum += diff[j]; dsum2 += diff[j]*diff[j]; if (diff[j] < dmn) dmn = diff[j]; if (diff[j] > dmx) dmx = diff[j]; }
        float dmean = dsum / 63.0f;
        feat[4] = dmean;
        feat[5] = sqrtf(dsum2/63.0f - dmean*dmean);
        feat[6] = dmx;
        feat[7] = dmn;
        // 8: max |diff|
        float maxabs = 0;
        for (int j = 0; j < 63; j++) { float a = diff[j] >= 0 ? diff[j] : -diff[j]; if (a > maxabs) maxabs = a; }
        feat[8] = maxabs;

        // diff2
        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff[j+1] - diff[j];
        // 9-11: mean, std, max |diff2|
        float d2sum = 0, d2sum2 = 0, d2maxabs = 0;
        for (int j = 0; j < 62; j++) { d2sum += diff2[j]; d2sum2 += diff2[j]*diff2[j]; float a = diff2[j] >= 0 ? diff2[j] : -diff2[j]; if (a > d2maxabs) d2maxabs = a; }
        float d2mean = d2sum / 62.0f;
        feat[9] = d2mean;
        feat[10] = sqrtf(d2sum2/62.0f - d2mean*d2mean);
        feat[11] = d2maxabs;

        // 12-13: autocorr lag 1, 2
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        float denom = 0;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        denom += 1e-8f;
        float ac1 = 0, ac2 = 0;
        for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
        feat[12] = ac1 / denom;
        feat[13] = ac2 / denom;

        // 14: zero-crossing rate of diff
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff[j] * diff[j+1] < 0) zc++;
        feat[14] = (float)zc / 62.0f;

        // 15: mean diff^2
        feat[15] = dsum2 / 63.0f;

        // 16-19: half-window stats
        float h1sum = 0, h1sum2 = 0, h2sum = 0, h2sum2 = 0;
        for (int j = 0; j < 32; j++) { h1sum += xf[j]; h1sum2 += xf[j]*xf[j]; }
        for (int j = 32; j < 64; j++) { h2sum += xf[j]; h2sum2 += xf[j]*xf[j]; }
        float h1mean = h1sum / 32.0f, h2mean = h2sum / 32.0f;
        feat[16] = h1mean;
        feat[17] = h2mean;
        feat[18] = sqrtf(h1sum2/32.0f - h1mean*h1mean);
        feat[19] = sqrtf(h2sum2/32.0f - h2mean*h2mean);

        // normalize and classify
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        for (int c = 0; c < C; c++) { score[c] = b[c]; for (int f = 0; f < F; f++) score[c] += feat[f] * W[(long)f * C + c]; }
        unsigned char best = score[1] > score[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```