```hypothesis
Family: label-resid — a robust per-position residual-statistics detector. Windows are noisy sinusoids quantized to bytes; the three injected anomaly types (spike, level shift, frequency change) all produce outliers with respect to the per-position mean/std of normal windows, while a plain linear model must waste capacity learning the sinusoid's shape position-by-position.
Training: decode bytes to x, estimate per-position mean/sd from label-0 windows, build 6 cheap hand-crafted features (max|z|, mean z^2, max first difference, half-window mean shift, sign-change count, max second difference), then pick the single best feature + threshold by accuracy on the tuning split (last 20% of train.in, file order). Final per-position stats are refit on all label-0 train windows. Everything is deterministic (sorts, fixed tie-breaks, no RNG).
Weights are tiny (2*d + F + 2 floats), so inference is a handful of adds/compares per item — far below label-linear's 64 table lookups per class. Failure mode: if no single feature separates well (e.g. anomalies not visible in residuals), tuned dev accuracy will fall to the majority floor (~0.895) and this family should be rejected.
```

```python
"""label-resid: robust per-position residual statistics detector for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Decode bytes to x = (b/255)*8 - 4. Per-position mean/sd from label-0 windows; 6 hand features;
single best feature + threshold chosen by accuracy on the tuning split (last 20% of train.in, file order).
Weights: int32 magic 0x52535231, d, F, best; float32 mu[d], sd[d], w[F] (one-hot), thr."""
import json, struct, sys

import numpy as np

MAGIC = 0x52535231
F = 6


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode(win):
    return win.astype(np.float64) / 255.0 * 8.0 - 4.0


def fit_stats(X, mask):
    V = X[mask]
    if len(V) == 0:
        V = X
    mu = V.mean(axis=0)
    sd = V.std(axis=0)
    sd = np.maximum(sd, 1e-3)
    return mu, sd


def features(Xd, mu, sd):
    """Xd: (n, d) decoded windows -> (n, F) features."""
    Z = (Xd - mu) / sd
    d = Xd.shape[1]
    h = d // 2
    f0 = np.abs(Z).max(axis=1)
    f1 = (Z * Z).mean(axis=1)
    dz = np.abs(np.diff(Xd, axis=1)) / sd[1:]
    f2 = dz.max(axis=1)
    sdbar = sd.mean()
    f3 = np.abs(Xd[:, h:].sum(axis=1) - Xd[:, :h].sum(axis=1)) / (h * sdbar)
    pos = Z[:, 1:] * Z[:, :-1] < 0
    f4 = pos.sum(axis=1).astype(np.float64)
    d2 = np.abs(Xd[:, 2:] - 2 * Xd[:, 1:-1] + Xd[:, :-2]) / sd[1:-1]
    f5 = d2.max(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5], axis=1)


def pick(ftr, y, ntr):
    """Choose (feature, threshold) maximizing accuracy on tuning val (rows ntr..end of tuning block).
    Candidates: midpoints of sorted tuning-train values, plus below-min and above-max."""
    A, B = ftr[:ntr], ftr[ntr:]
    yb = y[ntr:]
    best = (-1.0, F, 0.0)
    for j in range(F):
        v = np.sort(A[:, j])
        cands = np.empty(len(v) + 1)
        cands[0] = v[0] - 1.0
        cands[1:] = (v[:-1] + v[1:]) / 2.0
        cands[-1] = v[-1] + 1.0
        pred = B[:, j][:, None] > cands[None, :]
        acc = ((pred == yb[:, None]).mean(axis=0))
        k = int(np.argmax(acc))  # first max -> smallest threshold
        a = acc[k]
        # tie-break: higher accuracy, then lower feature index, then lower threshold
        if a > best[0] + 1e-15 or (abs(a - best[0]) <= 1e-15 and j < best[1]):
            if abs(a - best[0]) <= 1e-15 and j == best[1]:
                continue
            best = (a, j, float(cands[k]))
    return best[1], best[2]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    wins = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    W = np.stack([np.frombuffer(r, dtype=np.uint8) for r in wins])
    n = len(W)
    n80 = n - n // 5  # tuning split = last 20%, file order

    # tuning-stage stats from label-0 of the tuning-train block only
    mu0, sd0 = fit_stats(decode(W[:n80]), y[:n80] == 0)
    ft0 = features(decode(W[:n80]), mu0, sd0)
    best_f, thr = pick(ft0, y[:n80], n80)

    # final stats refit on all label-0 train windows (unsupervised part)
    mu, sd = fit_stats(decode(W), y == 0)
    w = np.zeros(F, dtype=np.float64)
    w[best_f] = 1.0
    out = struct.pack("<4i", MAGIC, d, F, best_f)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads N windows of d bytes, computes residual features against stored per-position stats,
 * scores with a one-hot weight vector, outputs one byte (0/1) per record. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, best;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&best, wb + 12, 4);
    if (magic != 0x52535231 || d < 1 || d > 4096 || F < 1 || F > 64 || best < 0 || best >= F ||
        nw != 16 + 4L * (2L * d + F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *w  = sd + d;
    float thr; memcpy(&thr, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xd = malloc(sizeof(double) * d);
    double *z  = malloc(sizeof(double) * d);
    double f[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xd[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
            z[j] = (xd[j] - (double)mu[j]) / (double)sd[j];
        }
        double f0 = 0.0, f1 = 0.0, f2 = 0.0, f4 = 0.0, f5 = 0.0, sdbar = 0.0;
        for (int j = 0; j < d; j++) {
            double az = z[j] < 0 ? -z[j] : z[j];
            if (az > f0) f0 = az;
            f1 += z[j] * z[j];
            sdbar += (double)sd[j];
        }
        f1 /= d; sdbar /= d;
        for (int j = 1; j < d; j++) {
            double ad = (xd[j] - xd[j - 1]) / (double)sd[j];
            if (ad < 0) ad = -ad;
            if (ad > f2) f2 = ad;
            if (z[j] * z[j - 1] < 0) f4 += 1.0;
        }
        for (int j = 1; j + 1 < d; j++) {
            double a2 = (xd[j + 1] - 2 * xd[j] + xd[j - 1]) / (double)sd[j];
            if (a2 < 0) a2 = -a2;
            if (a2 > f5) f5 = a2;
        }
        int h = d / 2;
        double sh = 0.0;
        for (int j = h; j < d; j++) sh += xd[j];
        for (int j = 0; j < h; j++) sh -= xd[j];
        double f3 = sh < 0 ? -sh : sh;
        f3 /= (double)h * sdbar;
        f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3; f[4] = f4; f[5] = f5;
        double s = 0.0;
        for (int j = 0; j < F; j++) s += (double)w[j] * f[j];
        unsigned char out = s > (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```