```hypothesis
Family: label-stat. Extract 10 statistical features from each 64-byte window (mean, variance, min, max, diff mean, diff variance, max |diff|, autocorr lag 1, autocorr lag 2, mean |diff|) and train a logistic regression. These features directly capture the three anomaly types (spike → large diff, level shift → step in diff, frequency change → autocorr shift) while reducing dimensionality 6.4×, so inference is faster. If dev accuracy does not beat label-linear, the feature set is insufficient for this task.
```

```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
F = 10  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    feat[:, 0] = x.mean(axis=1)
    # 1: variance
    feat[:, 1] = x.var(axis=1)
    # 2: min
    feat[:, 2] = x.min(axis=1)
    # 3: max
    feat[:, 3] = x.max(axis=1)
    # first differences
    d = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 4: diff mean
    feat[:, 4] = d.mean(axis=1)
    # 5: diff variance
    feat[:, 5] = d.var(axis=1)
    # 6: max |diff|
    feat[:, 6] = np.abs(d).max(axis=1)
    # 7: autocorr lag 1
    xc = x - feat[:, 0:1]
    num1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1)
    feat[:, 7] = np.where(den > 0, num1 / den, 0.0)
    # 8: autocorr lag 2
    num2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1)
    feat[:, 8] = np.where(den > 0, num2 / den, 0.0)
    # 9: mean |diff|
    feat[:, 9] = np.abs(d).mean(axis=1)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X_raw)  # (n, F)
    n, k = Z.shape
    assert k == F

    # normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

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

    # pack weights: magic, F, C, mu[F], sd[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat inference: ./infer weights.bin in.rec N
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
    if (var < 0) var = 0; // numerical safety

    feat[0] = mean;
    feat[1] = var;
    feat[2] = minv;
    feat[3] = maxv;

    // first differences
    float dsum = 0.0f, dsum2 = 0.0f;
    float max_abs_d = 0.0f, sum_abs_d = 0.0f;
    float d[63];
    for (int i = 0; i < 63; i++) {
        float diff = (float)x[i + 1] - (float)x[i];
        d[i] = diff;
        dsum += diff;
        dsum2 += diff * diff;
        float ad = fabsf(diff);
        sum_abs_d += ad;
        if (ad > max_abs_d) max_abs_d = ad;
    }
    float dmean = dsum / 63.0f;
    float dvar = dsum2 / 63.0f - dmean * dmean;
    if (dvar < 0) dvar = 0;

    feat[4] = dmean;
    feat[5] = dvar;
    feat[6] = max_abs_d;
    feat[9] = sum_abs_d / 63.0f;

    // autocorrelations
    float xc[64];
    float den = 0.0f;
    for (int i = 0; i < 64; i++) {
        xc[i] = (float)x[i] - mean;
        den += xc[i] * xc[i];
    }
    float num1 = 0.0f, num2 = 0.0f;
    for (int i = 0; i < 63; i++) num1 += xc[i] * xc[i + 1];
    for (int i = 0; i < 62; i++) num2 += xc[i] * xc[i + 2];
    feat[7] = (den > 0) ? num1 / den : 0.0f;
    feat[8] = (den > 0) ? num2 / den : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (F * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F], norm_feat[F], scores[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) norm_feat[j] = (feat[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < F; j++) {
            float f = norm_feat[j];
            for (int c = 0; c < C; c++) scores[c] += f * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```