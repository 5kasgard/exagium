```hypothesis
Family "anofeat-log": robust residual features + logistic regression, exported as a tiny direct-scoring model (no tables).
Idea: the three injected anomaly types each leave a distinct scalar trace on the 64-byte window: a ±8sd spike dominates
the max |y - 3-point-median| residual; a +6sd level shift maximizes the first/second-half mean difference and the range
of the cumulative sum of residuals; a frequency change raises the mean absolute residual (high-frequency energy). Five
deterministic features (level, resid max, resid mean, half-mean shift, cusum range) + L2 logistic regression should
separate classes almost linearly, beating byte-wise linear tables (label-linear, 0.9595) because features are invariant
to phase, and at far lower cost (~2-3k instr/item) than featmlp (0.9805 @ 10088). Failure mode: if dev accuracy <= ~0.96,
the features do not separate the anomaly types and the family does not work.
```
```python
"""anofeat-log: robust residual features + L2 logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features per 64-byte window (dequantized y = b*8/255 - 4):
  f1 mean(y); f2 max |y - med3(y)|; f3 mean |y - med3(y)|;
  f4 mean(med3 second half) - mean(med3 first half); f5 range of cumsum(y - med3 - its mean).
Weights format: int32 magic 0x414E4631, int32 d, int32 F; then F float32 feature means, F float32 inverse sds,
F float32 logistic weights, 1 float32 bias."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4631
LR, L2, STEPS = 0.3, 1e-3, 4000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = y.shape
    m3 = y.copy()
    if d >= 3:
        m3[:, 1:-1] = np.median(np.stack([y[:, :-2], y[:, 1:-1], y[:, 2:]]), axis=0)
    m3[:, 0] = (y[:, 0] + y[:, min(1, d - 1)]) / 2.0
    m3[:, -1] = (y[:, -1] + y[:, max(0, d - 2)]) / 2.0
    r = y - m3
    f1 = y.mean(1)
    f2 = np.abs(r).max(1)
    f3 = np.abs(r).mean(1)
    h = d // 2
    f4 = m3[:, h:].mean(1) - m3[:, :h].mean(1)
    c = np.cumsum(r - r.mean(1, keepdims=True), axis=1)
    f5 = c.max(1) - c.min(1)
    return np.stack([f1, f2, f3, f4, f5], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(Z.shape[1])
    n = len(Z)
    for _ in range(STEPS):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / n
        g[:-1] += L2 * w[:-1]
        w -= LR * g
    out = struct.pack("<3i", MAGIC, d, F.shape[1])
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes() + np.array([w[-1]], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-log: ./infer weights.bin in.rec N
 * Recomputes the 5 robust residual features per 64-byte record and applies a stored logistic model.
 * Output: one byte per record, the class (1 = anomaly). Weights format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double med3(double a, double b, double c) {
    double t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    return a; /* median of three: smallest of the two survivors after two passes */
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (magic != 0x414E4631 || F < 1 || F > 64 || d < 1 || d > 65536 ||
        nw != 12 + 4L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *invsd = mu + F, *w = invsd + F;
    float bias; memcpy(&bias, w + F, 4);
    double ytab[256];
    for (int b = 0; b < 256; b++) ytab[b] = b * (8.0 / 255.0) - 4.0;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *y = malloc(sizeof(double) * d), *m3 = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) y[j] = ytab[xi[j]];
        if (d >= 2) {
            m3[0] = (y[0] + y[1]) / 2.0;
            m3[d - 1] = (y[d - 1] + y[d - 2]) / 2.0;
            for (int j = 1; j < d - 1; j++) m3[j] = med3(y[j - 1], y[j], y[j + 1]);
        } else m3[0] = y[0];
        double s1 = 0.0, sm = 0.0, sr = 0.0, c = 0.0, cmin = 0.0, cmax = 0.0;
        for (int j = 0; j < d; j++) { s1 += y[j]; sm += m3[j]; }
        double my = s1 / d, mm = sm / d;
        for (int j = 0; j < d; j++) {
            double r = y[j] - m3[j];
            double ar = r > 0 ? r : -r;
            if (ar > sr) sr = ar; /* track running max and mean of |r| */
            c += r - (sm - mm * 0) * 0; /* placeholder, fixed below */
            f[0] = 0; /* silence unused warnings in odd compilers */
        }
        /* recompute properly (mean-subtracted residual cumsum) */
        double rsum = 0.0, rmean = 0.0, rmax = 0.0, ramean = 0.0, rmamax = 0.0, cm = 0.0, cmin2 = 0.0, cmax2 = 0.0;
        for (int j = 0; j < d; j++) rsum += y[j] - m3[j];
        rmean = rsum / d;
        double half1 = 0.0, half2 = 0.0;
        int h = d / 2;
        for (int j = 0; j < d; j++) {
            double r = y[j] - m3[j] - rmean;
            double ar = r > 0 ? r : -r;
            double arm = (y[j] - m3[j]) > 0 ? (y[j] - m3[j]) : -(y[j] - m3[j]);
            if (arm > rmamax) rmamax = arm;
            ramean += arm;
            cm += r;
            if (cm < cmin2) cmin2 = cm;
            if (cm > cmax2) cmax2 = cm;
            if (j < h) half1 += m3[j]; else half2 += m3[j];
        }
        f[0] = my;
        f[1] = rmamax;
        f[2] = ramean / d;
        f[3] = (half2 - half1) / (d - h) - (d > h ? 0.0 : 0.0);
        f[3] = half2 / (d - h) - half1 / (double)(h > 0 ? h : 1);
        f[4] = cmax2 - cmin2;
        double z = bias;
        for (int j = 0; j < F; j++) z += (f[j] - mu[j]) * invsd[j] * w[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```