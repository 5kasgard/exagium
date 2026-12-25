```hypothesis
Family: label-feat-logit — hand-crafted signal features + L2-regularized logistic regression fit by deterministic Newton iterations (closed-form linear algebra, no RNG, so byte-identical reruns are trivial).
Why it should do well: the three anomaly types have direct feature signatures — injected spikes dominate max|second difference| and deviation from a 5-sample window mean; level shifts show in the first-half vs second-half mean gap; frequency changes raise mean|first difference| and lower lag-1 autocorrelation relative to amplitude. A 10-feature logistic model on these should beat a 64-byte-table linear model that must learn them implicitly, at a fraction of the inference cost (~10 features vs 64 table lookups ×2 classes).
What would show it does not: if dev accuracy is at or below label-linear's (i.e., the engineered features miss one anomaly type, e.g. subtle frequency changes), the family fails and should be dropped.
```

```python
"""label-feat-logit: hand-crafted anomaly features + L2 logistic regression (Newton, deterministic).
python3 -s -P train.py card.json train.in train.key weights.bin
Features are computed on decoded samples v = b*8/255 - 4.0: mean, std, mean|d1|, mean|d2|, max|d2|,
half-mean gap, std(d1), max deviation from a 5-sample window mean, lag-1 autocorrelation, range.
Weights file: int32 magic 0x41464531 ('AFE1'), int32 k, then float32 mu[k], sd[k], w[k], b."""
import json, struct, sys

import numpy as np

LAM = 1.0
ITERS = 40


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: n x d uint8
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    d1 = v[:, 1:] - v[:, :-1]
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    m = v.mean(axis=1)
    sd = v.std(axis=1)
    f = [m, sd, np.abs(d1).mean(axis=1), np.abs(d2).mean(axis=1),
         np.abs(d2).max(axis=1),
         v[:, d // 2:].mean(axis=1) - v[:, :d // 2].mean(axis=1),
         d1.std(axis=1)]
    # max |v[i] - mean(v[i-2..i+2])| over interior i
    cs = np.cumsum(np.pad(v, ((0, 0), (1, 0))))[:, :].astype(np.float64)
    w5 = (cs[:, 5:] - cs[:, :-5]) / 5.0  # window mean ending at i+2, starts i-2
    dev = np.abs(v[:, 2:d - 2] - w5[:, 1:-1]).max(axis=1)
    f.append(dev)
    vc = v - m[:, None]
    f.append((vc[:, 1:] * vc[:, :-1]).mean(axis=1) / (sd * sd + 1e-12))
    f.append(v.max(axis=1) - v.min(axis=1))
    return np.stack(f, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    k = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)  # bias column
    w = np.zeros(k + 1)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -60, 60)))
        g = Z.T @ (p - y) + LAM * np.concatenate([w[:k], np.zeros(1)])
        r = p * (1 - p) + 1e-9
        H = (Z * r[:, None]).T @ Z
        H[np.arange(k), np.arange(k)] += LAM
        H[k, k] += 1e-9
        step = np.linalg.solve(H + 1e-9 * np.eye(k + 1), g)
        w -= step
    out = struct.pack("<2i", 0x41464531, k)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:k].astype("<f4").tobytes() + np.array([w[k]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-logit inference: ./infer weights.bin in.rec N
 * Recomputes the 10 hand-crafted features per 64-byte record in double precision and
 * applies the stored standardized logistic weights. Output record: one byte, 0 or 1.
 * Weights file: int32 magic 0x41464531, int32 k, float32 mu[k], sd[k], w[k], b[1]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define K 10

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

static double fabs_(double x) { return x < 0 ? -x : x; }

static void features(const unsigned char *xb, double *f) {
    double v[D];
    double s = 0, ss = 0, s1 = 0, s2 = 0, s1h = 0, s2h = 0;
    double maxd2 = 0, maxdev = 0, minv = 1e30, maxv = -1e30;
    for (int i = 0; i < D; i++) {
        v[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
        s += v[i];
        if (v[i] < minv) minv = v[i];
        if (v[i] > maxv) maxv = v[i];
    }
    double m = s / D;
    for (int i = 0; i < D; i++) { double e = v[i] - m; ss += e * e; }
    double var = ss / D, sd = var > 0 ? var : 0; /* population variance */
    double sdv = sd > 0 ? 1.0 : 0.0; /* placeholder, fixed below */
    (void)sdv;
    double std = 0;
    { double acc = 0; for (int i = 0; i < D; i++) acc += (v[i] - m) * (v[i] - m); std = acc / D; }
    /* d1, d2 stats; split-half mean|d1| */
    double md1 = 0, md2 = 0, stdd1_acc = 0, stdd1_acc2 = 0;
    double d1[D - 1];
    int nd1h1 = 0, nd1h2 = 0;
    double s1a = 0, s1b = 0;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = v[i + 1] - v[i];
        double a = fabs_(d1[i]);
        md1 += a;
        if (i < 31) { s1a += a; nd1h1++; }
        else if (i >= 32) { s1b += a; nd1h2++; }
    }
    md1 /= (D - 1);
    for (int i = 0; i < D - 1; i++) { double e = d1[i] - md1; stdd1_acc += e * e; }
    double stdd1 = stdd1_acc / (D - 1);
    for (int i = 0; i < D - 2; i++) {
        double d2v = v[i + 2] - 2.0 * v[i + 1] + v[i];
        double a = fabs_(d2v);
        md2 += a;
        if (a > maxd2) maxd2 = a;
    }
    md2 /= (D - 2);
    double halfgap = 0;
    { double a = 0, b = 0;
      for (int i = 0; i < D / 2; i++) a += v[i];
      for (int i = D / 2; i < D; i++) b += v[i];
      halfgap = b / (D - D / 2) - a / (D / 2); }
    /* max |v[i] - mean(v[i-2..i+2])|, i = 2..D-3 */
    for (int i = 2; i <= D - 3; i++) {
        double w = (v[i - 2] + v[i - 1] + v[i] + v[i + 1] + v[i + 2]) / 5.0;
        double a = fabs_(v[i] - w);
        if (a > maxdev) maxdev = a;
    }
    double ac1 = 0;
    for (int i = 0; i < D - 1; i++) ac1 += (v[i] - m) * (v[i + 1] - m);
    ac1 = ac1 / (D - 1) / (std + 1e-12);
    f[0] = m; f[1] = std; f[2] = md1; f[3] = md2; f[4] = maxd2;
    f[5] = halfgap; f[6] = stdd1; f[7] = maxdev; f[8] = ac1;
    f[9] = maxv - minv;
    (void)s1; (void)s2; (void)s1h; (void)s2h; (void)var; (void)ss;
    (void)stdd1_acc2; (void)nd1h1; (void)nd1h2; (void)s1a; (void)s1b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, kf;
    memcpy(&magic, wb, 4); memcpy(&kf, wb + 4, 4);
    if (magic != 0x41464531 || kf != K) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 8 + 4L * (3 * K + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + K;
    const float *w = sd + K;
    float bf; memcpy(&bf, sd + 2 * K, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[K];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double z = b;
        for (int j = 0; j < K; j++) {
            double sdj = sd[j] > 0.0f ? (double)sd[j] : 1.0;
            z += (double)w[j] * ((f[j] - (double)mu[j]) / sdj);
        }
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```