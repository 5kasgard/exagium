```hypothesis
Family: label-handfeat (handcrafted anomaly features + deterministic logistic head).
Each 64-byte window is decoded to floats and reduced to 10 physical statistics that match the three
injected anomaly types directly: max |y - median| and max |second difference| (spikes), max split-point
mean shift (level shifts), and half-window std/diff-energy/zero-crossing ratios (frequency changes),
plus generic spread stats. A ridge logistic model is fit by fixed-step full-batch gradient descent
(fully deterministic, no RNG), and the decision threshold is tuned on the card's tuning split
(last 20% of train.in), then the model is refit on all of train. Earlier hand-feature families
(anofeat/anomfeat) reached 0.978-0.9815 at a few thousand instructions per item, so a compact,
well-chosen feature set should beat label-linear's accuracy-cost point. infer.c only computes
10 features and a dot product, so cost should be ~2-4k instructions/item. Failure signature: if
dev accuracy <= ~0.96 (label-linear level), the fixed feature set misses anomaly structure and the
family should be abandoned.
```
```python
"""label-handfeat: handcrafted anomaly features + deterministic logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (on decoded samples x = b*(8/255)-4):
 f0 max|y-median|  f1 max|d1|  f2 max split-point mean shift  f3 log std-ratio halves
 f4 |zcr diff halves|  f5 std  f6 max|second diff|  f7 mean|y-mean|  f8 log diff-energy ratio
 f9 range
Weights: int32 magic 0x31484648 ('HHFA1'little), int32 nf; float32 mu[nf], sd[nf], w[nf], b, thr."""
import json, struct, sys
import numpy as np

MAGIC = 0x48464831
NF = 10
STEPS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0          # (n, 64)
    n, d = y.shape
    mu_t = y.mean(axis=1, keepdims=True)
    yc = y - mu_t
    med = np.median(y, axis=1)
    d1 = np.diff(y, axis=1)
    d2 = np.diff(d1, axis=1)
    s1, s2 = y[:, :d // 2], y[:, d // 2:]
    f0 = np.abs(y - med[:, None]).max(axis=1)
    f1 = np.abs(d1).max(axis=1)
    # max over split points of |mean before - mean after|
    csum = np.cumsum(y, axis=1)
    tot = csum[:, -1:]
    cuts = np.arange(2, d - 1)
    pre = csum[:, cuts - 1] / cuts
    post = (tot - csum[:, cuts - 1]) / (d - cuts)
    f2 = np.abs(pre - post).max(axis=1)
    sd1 = s1.std(axis=1); sd2 = s2.std(axis=1)
    f3 = np.log((sd1 + 1e-3) / (sd2 + 1e-3))
    def zcr(seg, m):
        s = seg - m
        return (s[:, 1:] * s[:, :-1] < 0).sum(axis=1) / (seg.shape[1] - 1)
    yc1, yc2 = yc[:, :d // 2], yc[:, d // 2:]
    f4 = np.abs(zcr(yc1, 0.0) - zcr(yc2, 0.0))
    f5 = y.std(axis=1)
    f6 = np.abs(d2).max(axis=1)
    f7 = np.abs(yc).mean(axis=1)
    e1 = (d1[:, :d // 2 - 1] ** 2).sum(axis=1)
    e2 = (d1[:, d // 2 - 1:] ** 2).sum(axis=1)
    f8 = np.log((e1 + 1e-3) / (e2 + 1e-3))
    f9 = y.max(axis=1) - y.min(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def fit_logistic(Z, y):
    n, k = Z.shape
    w = np.zeros(k); b = 0.0
    for _ in range(STEPS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    return w, b


def best_threshold(sc, y):
    order = np.argsort(sc)
    ss, yy = sc[order], y[order]
    cands = np.concatenate([[-1e9], (ss[1:] + ss[:-1]) / 2.0, [1e9]])
    best_acc, best_t = -1.0, 0.0
    for t in cands:
        pred = (sc >= t).astype(np.int64)
        acc = (pred == y).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ncut = n - n // 5  # tuning split: last 20% by file order
    F = features(X)
    # stage 1: fit on first 80%, tune threshold on tuning split
    mu = F[:ncut].mean(axis=0)
    sd = F[:ncut].std(axis=0); sd[sd == 0] = 1.0
    w, b = fit_logistic((F[:ncut] - mu) / sd, y[:ncut])
    sc_t = ((F[ncut:] - mu) / sd) @ w + b
    thr = best_threshold(sc_t, y[ncut:])
    # stage 2: refit on all of train, keep the tuned threshold
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd == 0] = 1.0
    w, b = fit_logistic((F - mu) / sd, y)
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-handfeat: ./infer weights.bin in.rec N
 * Reads weights: int32 magic 0x48464831, int32 nf; float32 mu[nf], sd[nf], w[nf], b, thr.
 * Each input record is 64 bytes; output is one byte 0/1. */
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

#define D 64
#define NF 10

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x48464831 || nf != NF ||
        nw != 8 + sizeof(float) * (3 * (long)nf + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + nf;
    const float *w = sd + nf;
    float b, thr;
    memcpy(&b, w + nf, 4); memcpy(&thr, w + nf + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out[1];
    double y[D], med[D >> 1 == 0 ? 1 : D];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0;
        for (int j = 0; j < D; j++) { y[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += y[j]; }
        mean /= D;
        memcpy(med, y, sizeof(double) * D);
        qsort(med, D, sizeof(double), cmpd);
        double median = 0.5 * (med[31] + med[32]);
        /* features */
        double f0 = 0, f1 = 0, f6 = 0, f7 = 0, vmax = y[0], vmin = y[0];
        for (int j = 0; j < D; j++) {
            double a = y[j] - median; if (a < 0) a = -a; if (a > f0) f0 = a;
            a = y[j] - mean; if (a < 0) a = -a; f7 += a;
            if (y[j] > vmax) vmax = y[j];
            if (y[j] < vmin) vmin = y[j];
        }
        f7 /= D;
        for (int j = 0; j < D - 1; j++) {
            double a = y[j + 1] - y[j]; if (a < 0) a = -a; if (a > f1) f1 = a;
        }
        for (int j = 0; j < D - 2; j++) {
            double a = y[j + 2] - 2.0 * y[j + 1] + y[j]; if (a < 0) a = -a; if (a > f6) f6 = a;
        }
        /* f2: max split-point mean shift */
        double csum = 0.0, tot = 0.0, f2 = 0;
        for (int j = 0; j < D; j++) tot += y[j];
        for (int c = 2; c < D - 1; c++) {
            csum = 0.0;
            for (int j = 0; j < c; j++) csum += y[j];
            double sh = csum / c - (tot - csum) / (D - c);
            if (sh < 0) sh = -sh; if (sh > f2) f2 = sh;
        }
        /* half stats */
        double m1 = 0, m2 = 0, s1 = 0, s2 = 0, e1 = 0, e2 = 0;
        int z1 = 0, z2 = 0, h = D / 2;
        for (int j = 0; j < h; j++) m1 += y[j];
        for (int j = h; j < D; j++) m2 += y[j];
        m1 /= h; m2 /= h;
        for (int j = 0; j < h; j++) { double a = y[j] - m1; s1 += a * a; }
        for (int j = h; j < D; j++) { double a = y[j] - m2; s2 += a * a; }
        s1 = s1 / (h - 1); s2 = s2 / (h - 1);
        for (int j = 0; j < h - 1; j++) {
            double d = y[j + 1] - y[j]; e1 += d * d;
            double a1 = y[j] - mean, a2 = y[j + 1] - mean;
            if (a1 * a2 < 0) z1++;
        }
        for (int j = h; j < D - 1; j++) {
            double d = y[j + 1] - y[j]; e2 += d * d;
            double a1 = y[j] - mean, a2 = y[j + 1] - mean;
            if (a1 * a2 < 0) z2++;
        }
        double f[D];
        f[0] = f0;
        f[1] = f1;
        f[2] = f2;
        f[3] = log((s1 + 1e-3) / (s2 + 1e-3));
        f[4] = fabs((double)z1 / (h - 1) - (double)z2 / (D - h - 1));
        { double v = 0; for (int j = 0; j < D; j++) { double a = y[j] - mean; v += a * a; } f[5] = v / (D - 1); }
        f[6] = f6;
        f[7] = f7;
        f[8] = log((e1 + 1e-3) / (e2 + 1e-3));
        f[9] = vmax - vmin;
        double s = b;
        for (int j = 0; j < NF; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        out[0] = (s >= (double)thr) ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```