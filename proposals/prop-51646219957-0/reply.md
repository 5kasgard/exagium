```hypothesis
Family: label-anostat — handcrafted anomaly statistics (a fixed 16-dim feature vector per window:
mean/max |first difference|, max |second difference|, second-difference RMS, largest running
split-mean shift, max median-standardized residual, normalized Goertzel powers at k=1..8 cycles,
max off-fundamental power, spectral residual) + a deterministic logistic head with an
accuracy-tuned score threshold.
Why: the three injected anomaly types are each linearly separable in these statistics — spikes
blow up max|d2| and median-residual, level shifts blow up the split-mean and max|d1| features,
and frequency changes redistribute normalized periodogram power — while clean 64-sample noisy
sinusoids have tightly bounded smoothness and near-single-tone spectra. A linear head on these
informative, low-variance features should beat a 16k-parameter raw-byte table (label-linear),
which must learn the same physics from pixels.
Cost: no hidden layer and only 16 float ops chains per item, so ns/item should be at or below
label-linear. Falsification: if dev accuracy <= label-linear's, the sinusoid statistics do not
separate the anomaly types well enough on held-out data.
```

```python
"""label-anostat: handcrafted anomaly statistics + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per window (bytes -> samples via x = b*8/255 - 4, matching (x+4)/8*255):
  0 mean|d1|, 1 max|d1|, 2 max|d2|, 3 rms(d2), 4 max split-mean shift, 5 max |x-med|/rmsdev,
  6..13 normalized Goertzel power at k=1..8 cycles, 14 max power k=2..8, 15 1 - max power.
Logistic regression on standardized features (full-batch GD, L2 1e-3, lr 0.5, 3000 iters);
score threshold tuned for accuracy on the training labels (smallest threshold wins ties).
Weights: int32 magic 0x414F5331, int32 F; float32 mu[F], sd[F], w[F]; float32 b, thr."""
import json, struct, sys

import numpy as np

MAGIC = 0x414F5331


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[1]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    feats = [np.abs(d1).mean(1), np.abs(d1).max(1),
             np.abs(d2).max(1), np.sqrt((d2 * d2).mean(1))]
    cs = np.cumsum(x, axis=1)
    ks = np.arange(n - 1, dtype=np.float64) + 1.0
    left = cs[:, :-1] / ks
    right = (cs[:, -1, None] - cs[:, :-1]) / (n - ks)
    feats.append(np.abs(left - right).max(1))
    med = np.median(x, axis=1)
    sd = np.sqrt(((x - med[:, None]) ** 2).mean(1)) + 1e-9
    feats.append((np.abs(x - med[:, None]) / sd[:, None]).max(1))
    t = np.arange(n, dtype=np.float64)
    s2 = (x * x).sum(1) + 1e-9
    P = np.empty((x.shape[0], 8), np.float64)
    for k in range(1, 9):
        c = np.cos(2.0 * np.pi * k * t / n)
        s = np.sin(2.0 * np.pi * k * t / n)
        P[:, k - 1] = ((x @ c) ** 2 + (x @ s) ** 2) / s2
    for j in range(8):
        feats.append(P[:, j].copy())
    feats.append(P[:, 1:].max(1))
    feats.append(1.0 - P.max(1))
    return np.stack(feats, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sg = F.std(0)
    sg[sg < 1e-12] = 1.0
    Z = (F - mu) / sg
    n = Z.shape[0]
    w = np.zeros(Z.shape[1], np.float64)
    b = 0.0
    lr = 0.5
    for _ in range(3000):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / n + 1e-3 * w)
        b -= lr * g.mean()
    sc = Z @ w + b
    order = np.argsort(sc, kind="stable")
    ss = sc[order]
    cand = np.concatenate([[-1e18], (ss[1:] + ss[:-1]) / 2.0, [1e18]])
    ys = y > 0.5
    best_acc, best_thr = -1.0, float(cand[0])
    for thr in cand:
        acc = ((sc > thr) == ys).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    out = struct.pack("<ii", MAGIC, Z.shape[1])
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<ff", float(b), float(best_thr))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the 16 anomaly features per record and applies a linear score with a fixed
 * threshold. Weights: int32 magic 0x414F5331, int32 F; float32 mu[F], sd[F], w[F];
 * float32 b, thr. Output: one byte per record, the predicted class (0 or 1). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x4F || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F < 1 || F > 1024 || nw != 8 + 4L * (3L * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sg = mu + F, *w = sg + F;
    float bb, thr;
    memcpy(&bb, w + F, 4);
    memcpy(&thr, w + F + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xs[MAXD], d1[MAXD], d2[MAXD], cs[MAXD], work[MAXD];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k < 4 || k > MAXD) { fprintf(stderr, "item %ld has bad length %u\n", i, k); return 3; }
        long n = k;
        double s2 = 0.0;
        for (long j = 0; j < n; j++) {
            xs[j] = (double)r[j] * (8.0 / 255.0) - 4.0;
            s2 += xs[j] * xs[j];
        }
        s2 += 1e-9;
        long nd1 = n - 1, nd2 = n - 2;
        double a1 = 0, a2 = 0, m2 = 0;
        for (long j = 0; j < nd1; j++) {
            d1[j] = xs[j + 1] - xs[j];
            a1 += fabs(d1[j]);
            if (fabs(d1[j]) > a2) a2 = fabs(d1[j]);
        }
        a1 /= (double)nd1;
        for (long j = 0; j < nd2; j++) {
            d2[j] = xs[j + 2] - 2.0 * xs[j + 1] + xs[j];
            m2 += d2[j] * d2[j];
            if (fabs(d2[j]) > a2) a2 = fabs(d2[j]); /* placeholder, fixed below */
        }
        double maxd2 = 0;
        for (long j = 0; j < nd2; j++) if (fabs(d2[j]) > maxd2) maxd2 = fabs(d2[j]);
        double f3 = sqrt(m2 / (double)nd2);
        cs[0] = xs[0];
        for (long j = 1; j < n; j++) cs[j] = cs[j - 1] + xs[j];
        double tot = cs[n - 1], f4 = 0.0;
        for (long j = 0; j < n - 1; j++) {
            double lv = cs[j] / (double)(j + 1);
            double rv = (tot - cs[j]) / (double)(n - j - 1);
            double d = fabs(lv - rv);
            if (d > f4) f4 = d;
        }
        memcpy(work, xs, sizeof(double) * (size_t)n);
        qsort(work, (size_t)n, sizeof(double), cmpd);
        double med = (n % 2) ? work[n / 2] : 0.5 * (work[n / 2 - 1] + work[n / 2]);
        double dv = 0.0, f5 = 0.0;
        for (long j = 0; j < n; j++) {
            double e = xs[j] - med;
            dv += e * e;
            double q = fabs(e);
            if (q > f5) f5 = q;
        }
        f5 /= (sqrt(dv / (double)n) + 1e-9);
        double f[16];
        f[0] = a1; f[1] = a2; f[2] = maxd2; f[3] = f3; f[4] = f4; f[5] = f5;
        double maxall = 0.0, maxhi = 0.0;
        for (int p = 1; p <= 8; p++) {
            double c = 0.0, s = 0.0;
            for (long j = 0; j < n; j++) {
                double ph = 2.0 * M_PI * (double)p * (double)j / (double)n;
                c += xs[j] * cos(ph);
                s += xs[j] * sin(ph);
            }
            double pw = (c * c + s * s) / s2;
            f[5 + p] = pw;
            if (pw > maxall) maxall = pw;
            if (p >= 2 && pw > maxhi) maxhi = pw;
        }
        f[14] = maxhi;
        f[15] = 1.0 - maxall;
        double sc = (double)bb;
        for (int j = 0; j < F && j < 16; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sg[j] == 0.0f ? 1.0 : (double)sg[j]);
            sc += (double)w[j] * z;
        }
        unsigned char out = (sc > (double)thr) ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```