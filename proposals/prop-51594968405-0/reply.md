```hypothesis
Family: label-anofeat — a fixed feature extractor that decodes the 64 bytes back to samples and computes five
deterministic anomaly features (max normalized second difference = spike; best-split mean shift = level shift;
roughness ratio sd(d2)/sd(d1) and raw sd(d1) = frequency change; max absolute deviation), followed by a tiny
logistic regression trained on train.in. The three injected anomaly types (spike, level shift, frequency change)
map almost one-to-one onto these features, so a 5-parameter model should beat a 64-input linear model that must
learn the same structure from raw bytes, at ~50x lower inference cost. Failure mode: if the sinusoid phase/
frequency/amplitude diversity makes the feature distributions of anomalous and normal windows overlap heavily
(e.g. normal windows show spurious best-split scores), dev accuracy will fall to the majority floor (~0.895)
or below label-linear; then this family does not help.
```

```python
"""label-anofeat: engineered anomaly features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG used)
Features (on decoded samples v = b*8/255 - 4):
  f1 max|second difference| / sd(second difference)      -> single-sample spike
  f2 max_t |mean(v[:t]) - mean(v[t:])| * sqrt(t*(64-t))  -> level shift
  f3 sd(second difference) / sd(first difference)        -> frequency change (roughness ratio)
  f4 sd(first difference)                                 -> frequency change (absolute)
  f5 max |v - mean(v)|                                    -> gross outlier support
Weights: int32 magic 0x414E4C31, nfeat F; float32 mean[F], sd[F], w[F], bias."""
import json, struct, sys

import numpy as np

STEPS, LR, L2 = 4000, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    sd1 = d1.std(axis=1) + 1e-9
    sd2 = d2.std(axis=1) + 1e-9
    f1 = np.abs(d2).max(axis=1) / sd2
    c = np.cumsum(v, axis=1)
    tot = c[:, -1:]
    t = np.arange(1, v.shape[1])
    m1 = c[:, t - 1] / t
    m2 = (tot - c[:, t - 1]) / (v.shape[1] - t)
    f2 = (np.abs(m1 - m2) * np.sqrt(t * (v.shape[1] - t))).max(axis=1)
    f3 = sd2 / sd1
    f4 = sd1
    f5 = np.abs(v - v.mean(axis=1, keepdims=True)).max(axis=1)
    return np.stack([f1, f2, f3, f4, f5], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(Z.shape[1])
    for _ in range(STEPS):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y) + L2 * np.r_[w[:-1], 0.0]
        w -= LR * g
    out = struct.pack("<2i", 0x414E4C31, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes() + np.array([w[-1]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features are recomputed per record from the 64 decoded samples and scored with a stored
 * logistic weight vector. Weights: int32 magic 0x414E4C31, int32 F; float32 mean[F], sd[F], w[F], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAXF 8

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

static double feat(const double *v, double *work, int fi) {
    double d1[D - 1], d2[D - 2];
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double s1 = 0, s1sq = 0, s2 = 0, s2sq = 0, m2 = 0;
    for (int i = 0; i < D - 1; i++) { s1 += d1[i]; s1sq += d1[i] * d1[i]; }
    for (int i = 0; i < D - 2; i++) { s2 += d2[i]; s2sq += d2[i] * d2[i]; if (fabs(d2[i]) > m2) m2 = fabs(d2[i]); }
    double sd1 = sqrt(s1sq / (D - 1) - (s1 / (D - 1)) * (s1 / (D - 1))) + 1e-9;
    double sd2 = sqrt(s2sq / (D - 2) - (s2 / (D - 2)) * (s2 / (D - 2))) + 1e-9;
    switch (fi) {
    case 0: return m2 / sd2;
    case 2: return sd2 / sd1;
    case 3: return sd1;
    default: break;
    }
    if (fi == 1) { /* best split of the mean, weighted by sqrt(t*(64-t)) */
        double c = 0, best = 0;
        for (int t = 1; t < D; t++) {
            c += v[t - 1];
            double m1v = c / t, m2v = (work[0] - c) / (D - t);
            double sc = fabs(m1v - m2v) * sqrt((double)t * (D - t));
            if (sc > best) best = sc;
        }
        return best;
    }
    /* fi == 4: max |v - mean| */
    double mean = work[0] / D, m = 0;
    for (int i = 0; i < D; i++) { double a = fabs(v[i] - mean); if (a > m) m = a; }
    return m;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 8 || hd[0] != 0x414E4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1];
    if (F < 1 || F > MAXF || nw != 8 + 4L * 3 * F) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 2), *sd = mu + F, *w = sd + F;
    double bias = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], work[2];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        work[0] = 0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; work[0] += v[j]; }
        double z = 0;
        for (int fi = 0; fi < F; fi++) {
            double f = feat(v, work, fi);
            double s = sd[fi] > 1e-9f ? sd[fi] : 1.0f;
            z += w[fi] * ((f - mu[fi]) / s);
        }
        z += bias;
        out1 = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```