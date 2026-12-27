```hypothesis
Family: label-statfeat — hand-crafted signal-statistics features (spike residual, max/mean first- and second-difference energy, best two-segment level shift, half-mean shift, zero crossings, argmax position, outlier fraction) fed to a logistic regression, z-scored with training stats.
Why: label-linear must learn temporal structure from 64 raw byte tables with a linear model; the three anomaly types here (spike, level shift, frequency change) are nearly linearly separable in these 12 statistics, so far fewer parameters and much better sample efficiency (n=4000, 9.5% positives). Inference is ~12 features + a dot product per item, far cheaper per item than 64 table lookups.
Falsification: if dev accuracy of statfeat does not exceed label-linear (or cost per item is not lower at equal accuracy), the features are missing the anomaly structure and the family should be dropped.
```

```python
"""label-statfeat: hand-crafted window statistics + logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed identically in infer.c, in double):
 f0 mean, f1 std, f2 max|d1|, f3 mean|d1|, f4 max|d2|, f5 mean|d2|,
 f6 max split shift |mean(left)-mean(right)| over i in [4, d-4],
 f7 max |v[i] - mean(neighbours)| (interior; edges |v0-v1|, |v_{d-1}-v_{d-2}|),
 f8 zero crossings of d1 / d, f9 |argmax - center| / center,
 f10 |mean(first half) - mean(second half)|, f11 fraction of |d2| > 1.
Weights: int32 magic 0x31544153, nf, C, 0; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X, dtype=np.float64)
    v = X * (8.0 / 255.0) - 4.0
    n, d = v.shape
    d1 = np.diff(v, axis=1)
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    F = np.empty((n, 12), dtype=np.float64)
    F[:, 0] = v.mean(1)
    F[:, 1] = v.std(1)
    F[:, 2] = np.abs(d1).max(1)
    F[:, 3] = np.abs(d1).mean(1)
    F[:, 4] = np.abs(d2).max(1)
    F[:, 5] = np.abs(d2).mean(1)
    cs = np.cumsum(v, axis=1)
    tot = cs[:, -1]
    idx = np.arange(4, d - 4)
    left = cs[:, idx - 1] / idx
    right = (tot[:, None] - cs[:, idx - 1]) / (d - idx)
    F[:, 6] = np.abs(left - right).max(1)
    mid = v[:, 1:-1] - (v[:, :-2] + v[:, 2:]) / 2.0
    e = np.maximum(np.abs(mid).max(1), np.maximum(np.abs(v[:, 0] - v[:, 1]), np.abs(v[:, -1] - v[:, -2])))
    F[:, 7] = e
    F[:, 8] = (d1[:, :-1] * d1[:, 1:] < 0).mean(1)
    am = v.argmax(1)
    c = (d - 1) / 2.0
    F[:, 9] = np.abs(am - c) / c
    h = d // 2
    F[:, 10] = np.abs(v[:, :h].mean(1) - v[:, h:].mean(1))
    F[:, 11] = (np.abs(d2) > 1.0).mean(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C), np.float64)
    b = np.zeros(C, np.float64)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    n = len(y)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                vv *= 0.999; vv += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31544153, nf, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: ./infer weights.bin in.rec N — computes the 12 window statistics (see train.py)
 * in double, z-scores them with stored stats, and emits the argmax class byte per record. */
#include <math.h>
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

#define NF 12
#define MAXD 4096

static void compute_feats(const unsigned char *xb, int d, double *F) {
    double v[MAXD];
    if (d < 4 || d > MAXD) { fprintf(stderr, "bad record length\n"); exit(3); }
    for (int i = 0; i < d; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += v[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double e = v[i] - mean; var += e * e; }
    var /= d;
    F[0] = mean; F[1] = sqrt(var);
    double mxd1 = 0, md1 = 0, mxd2 = 0, md2 = 0;
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(v[i + 1] - v[i]);
        if (a > mxd1) mxd1 = a; md1 += a;
    }
    md1 /= (d - 1);
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]);
        if (a > mxd2) mxd2 = a; md2 += a;
    }
    md2 /= (d - 2);
    F[2] = mxd1; F[3] = md1; F[4] = mxd2; F[5] = md2;
    double tot = 0.0, cs[MAXD];
    for (int i = 0; i < d; i++) { tot += v[i]; cs[i] = tot; }
    double shift = 0.0;
    for (int i = 4; i <= d - 4; i++) {
        double left = cs[i - 1] / i;
        double right = (tot - cs[i - 1]) / (d - i);
        double a = fabs(left - right);
        if (a > shift) shift = a;
    }
    F[6] = shift;
    double e = fabs(v[0] - v[1]);
    if (fabs(v[d - 1] - v[d - 2]) > e) e = fabs(v[d - 1] - v[d - 2]);
    for (int i = 1; i + 1 < d; i++) {
        double a = fabs(v[i] - (v[i - 1] + v[i + 1]) / 2.0);
        if (a > e) e = a;
    }
    F[7] = e;
    int zc = 0;
    for (int i = 0; i + 2 < d; i++)
        if ((v[i + 1] - v[i]) * (v[i + 2] - v[i + 1]) < 0.0) zc++;
    F[8] = (double)zc / (double)(d - 2);
    int am = 0;
    for (int i = 1; i < d; i++) if (v[i] > v[am]) am = i;
    double c = (d - 1) / 2.0;
    F[9] = fabs((double)am - c) / c;
    int h = d / 2;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < h; i++) m1 += v[i];
    for (int i = h; i < d; i++) m2 += v[i];
    F[10] = fabs(m1 / h - m2 / (d - h));
    int cnt = 0;
    for (int i = 0; i + 2 < d; i++)
        if (fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]) > 1.0) cnt++;
    F[11] = (double)cnt / (double)(d - 2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)0x31544153) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nf < 1 || nf > 4096 ||
        nw != 16 + 4L * (2 * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    float s[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 4 || (int)k > MAXD) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        compute_feats(xi, (int)k, F);
        double sc[NF];
        for (int j = 0; j < nf && j < NF; j++) sc[j] = (F[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) {
            double a = b[c];
            for (int j = 0; j < nf && j < NF; j++) a += W[(long)j * C + c] * sc[j];
            s[c] = (float)a;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```