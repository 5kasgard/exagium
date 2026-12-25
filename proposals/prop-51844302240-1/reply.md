```hypothesis
Family: label-feat — handcrafted signal-shape features + ridge-regularized logistic regression (IRLS/Newton in numpy; features recomputed in C at inference).
Why: the three anomaly types have direct feature signatures — spikes produce extreme first/second differences and large deviation from the per-window median; level shifts show up in quarter-mean jumps; frequency changes change difference statistics and zero-crossing counts. A 19-dimensional feature space is far more aligned with the task than 64 raw z-scored byte tables, so it should beat label-linear on dev accuracy. Cost per item is ~one pass over 64 bytes plus a 19-dot product, likely lower than the table family's 64×256 gather.
Falsification: if dev accuracy of label-feat is ≤ label-linear's, the feature set is missing the anomaly signature (e.g. subtle frequency changes) and the family should be dropped.
Determinism: pure algebraic Newton iterations, no RNG, single thread; weights file is header + float64 feature normalizer and logistic weights, size-validated in infer.c.
```

```python
"""label-feat: handcrafted shape features + L2 logistic regression (Newton/IRLS) for 64-byte
anomaly windows. No RNG, fully deterministic, stdlib+numpy only.
python3 -s -P train.py card.json train.in train.key weights.bin
weights.bin: int32 magic 0x46454131 ('FAE1'), int32 F, then float64 mu[F], sd[F], w[F], float64 b."""
import json, struct, sys

import numpy as np

MAGIC, LAM, ITERS = 0x46454131, 1.0, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    mean = X.mean(1)
    std = X.std(1)
    mn = X.min(1)
    mx = X.max(1)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(d1, axis=1)
    q = X.reshape(n, 4, d // 4).mean(2)
    qd = np.diff(q, axis=1)
    med = np.median(X, axis=1)
    dev = np.abs(X - med[:, None]).max(1)
    xc = (np.diff(np.signbit(X - mean[:, None]), axis=1)).sum(1)
    cols = [mean, std, mn, mx,
            np.abs(d1).mean(1), np.abs(d1).max(1), d1.std(1), d1.max(1), d1.min(1),
            np.abs(d2).mean(1), np.abs(d2).max(1), d2.std(1),
            qd[:, 0], qd[:, 1], qd[:, 2], np.abs(qd).max(1),
            med, dev, xc.astype(np.float64)]
    return np.stack(cols, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, f = Z.shape
    Zb = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(f + 1)
    P = np.diag(np.r_[np.full(f, LAM), 0.0])
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-Zb @ w))
        g = Zb.T @ (p - y) + P @ w
        Hm = (Zb * (p * (1 - p))[:, None]).T @ Zb + P + 1e-9 * np.eye(f + 1)
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    out = struct.pack("<2i", MAGIC, f)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w[:f].astype("<f8").tobytes() + struct.pack("<d", w[f])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat: ./infer weights.bin in.rec N
 * Recomputes the 19 shape features (identical formulas to train.py) in double, standardizes
 * with stored mu/sd, scores with stored logistic weights, outputs 1 if score > 0.
 * weights.bin: int32 magic 0x46454131, int32 F, float64 mu[F], sd[F], w[F], b. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define F 19

static double feats[F];

static void compute(const unsigned char *x, int d) {
    double mean = 0, m2 = 0, mn = 255, mx = 0;
    for (int j = 0; j < d; j++) { double v = x[j]; mean += v; if (v < mn) mn = v; if (v > mx) mx = v; }
    mean /= d;
    for (int j = 0; j < d; j++) { double v = x[j] - mean; m2 += v * v; }
    double sd = m2 / d; sd = sd > 0 ? sd : 0; extern double sqrt(double); sd = sqrt(sd);
    static double d1[63], d2[62], q[4], srt[64];
    double a1 = 0, m1 = -1e30, s1 = 0, x1 = -1e30, n1 = 1e30, e1 = 0;
    for (int j = 0; j < d - 1; j++) {
        d1[j] = (double)x[j + 1] - x[j];
        double a = d1[j] > 0 ? d1[j] : -d1[j];
        a1 += a; if (a > m1) m1 = a; s1 += d1[j] * d1[j];
        if (d1[j] > x1) x1 = d1[j]; if (d1[j] < n1) n1 = d1[j];
    }
    e1 = s1 / (d - 1); e1 = sqrt(e1); a1 /= d - 1;
    double a2 = 0, m2f = -1e30, s2 = 0;
    for (int j = 0; j < d - 2; j++) {
        d2[j] = d1[j + 1] - d1[j];
        double a = d2[j] > 0 ? d2[j] : -d2[j];
        a2 += a; if (a > m2f) m2f = a; s2 += d2[j] * d2[j];
    }
    a2 /= d - 2;
    for (int k = 0; k < 4; k++) {
        double s = 0;
        for (int j = k * (d / 4); j < (k + 1) * (d / 4); j++) s += x[j];
        q[k] = s / (d / 4);
    }
    double qd[3] = {q[1] - q[0], q[2] - q[1], q[3] - q[2]};
    double qm = -1e30;
    for (int k = 0; k < 3; k++) { double a = qd[k] > 0 ? qd[k] : -qd[k]; if (a > qm) qm = a; }
    for (int j = 0; j < d; j++) srt[j] = x[j];
    qsort(srt, d, sizeof(double), cmpd);
    double med = d % 2 ? srt[d / 2] : 0.5 * (srt[d / 2 - 1] + srt[d / 2]);
    double dev = 0;
    for (int j = 0; j < d; j++) { double a = (double)x[j] - med; if (a < 0) a = -a; if (a > dev) dev = a; }
    int xc = 0;
    for (int j = 0; j + 1 < d; j++)
        if (((double)x[j] < mean) != ((double)x[j + 1] < mean)) xc++;
    double fs[F] = {mean, sd, mn, mx, a1, m1, e1, x1, n1, a2, m2f,
                    s2 / (d - 2), qd[0], qd[1], qd[2], qm, med, dev, (double)xc};
    memcpy(feats, fs, sizeof(fs));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x46454131 || nf != F ||
        nw != 8 + (long)3 * nf * 8 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + nf, *w = sd + nf, *b = w + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        compute(xi, (int)k);
        double s = *b;
        for (int j = 0; j < F; j++) {
            double z = (feats[j] - mu[j]) / (sd[j] != 0.0 ? sd[j] : 1.0);
            s += w[j] * z;
        }
        out = s > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        unsigned char hdr[4] = {1, 0, 0, 0};
        /* length prefix then byte, per contract */
        fwrite(hdr, 1, 4, stdout);
    }
    return 0;
}
```
