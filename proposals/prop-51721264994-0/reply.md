```hypothesis
Family "label-sigfeat": hand-crafted signal-shape features + logistic head, stored as a tiny weights file.
Anomaly windows here are 64-sample sinusoids with injected spikes, level shifts, or frequency changes.
A plain linear table on raw bytes must learn detrending implicitly, which is hard from 3600 positives-scarce rows.
Instead I dequantize each window, remove a linear trend, and extract 6 features: max/rms residual (spike),
max second difference (spike), max 8-vs-8 block mean difference (level shift), max half-window DFT magnitude
difference at 1..6 cycles (frequency change), and window std. A weighted logistic regression on these
standardized features, plus a decision offset tuned on training accuracy, should separate all three anomaly
types at a fraction of the cost. If dev accuracy does not beat label-linear (~0.90 expected), the features
miss the anomaly modes and the family fails.
```

```python
"""label-sigfeat: signal-shape features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Weights: int32 magic 0x314C4E41, int32 F; float32 mu[F], sd[F], w[F], b, off.
infer predicts 1 iff sum(w*(f-mu)/sd)+b+off > 0."""
import json, math, struct, sys

import numpy as np

F = 6
MAGIC = 0x314C4E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequant(b):
    return b.astype(np.float64) * 8.0 / 255.0 - 4.0


def feats(z):
    n = len(z)
    i = np.arange(n, dtype=np.float64)
    ic = i - (n - 1) / 2.0
    a = np.dot(ic, z - z.mean()) / np.dot(ic, ic)
    b0 = z.mean() - a * (n - 1) / 2.0
    r = z - (a * i + b0)
    f1 = np.abs(r).max()
    f2 = math.sqrt(float(np.dot(r, r)) / n)
    d2 = z[2:] - 2.0 * z[1:-1] + z[:-2]
    f3 = np.abs(d2).max()
    f4 = 0.0
    for s in range(8, n - 7):
        d = abs(z[s - 8:s].mean() - z[s:s + 8].mean())
        if d > f4:
            f4 = d
    f5 = 0.0
    idx = np.arange(n // 2)
    for k in range(1, 7):
        e = np.exp(-2j * math.pi * k * idx / (n // 2))
        a1 = abs(np.dot(z[:n // 2], e)) / (n // 4)
        a2 = abs(np.dot(z[n // 2:], e)) / (n // 4)
        if abs(a1 - a2) > f5:
            f5 = abs(a1 - a2)
    f6 = z.std()
    return np.array([f1, f2, f3, f4, f5, f6])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Z = np.stack([feats(dequant(row)) for row in X])
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd < 1e-12] = 1.0
    Zs = (Z - mu) / sd
    # weighted full-batch logistic GD (deterministic)
    w = np.zeros(F)
    b = 0.0
    pw = np.where(y == 1, (n - y.sum()) / max(y.sum(), 1), 1.0)
    lr, iters = 0.2, 3000
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Zs @ w + b)))
        g = (pw * (p - y))[:, None] * Zs
        w -= lr * g.mean(0) / pw.mean() * 0.0 + lr * g.mean(0)
        b -= lr * float((pw * (p - y)).mean()) / pw.mean()
    # decision offset maximizing training accuracy (sweep over sorted scores)
    s = Zs @ w + b
    order = np.argsort(s, kind="stable")
    ss, yy = s[order], y[order]
    pos_above = np.concatenate([np.cumsum(yy[::-1] == 1)[::-1], [0]])
    neg_above = np.concatenate([np.cumsum(yy[::-1] == 0)[::-1], [0]])
    # candidate: predict 1 where score > cut, cut between consecutive scores (and below all)
    cands = np.concatenate([[ss[0] - 1.0], (ss[:-1] + ss[1:]) / 2.0, [ss[-1] + 1.0]])
    corr = np.where(pos_above >= neg_above, pos_above, neg_above)
    best = int(np.argmax(corr))  # first max wins
    off = -cands[best]
    out = struct.pack("<ii", MAGIC, F)
    out += np.concatenate([mu, sd, w, [b, off]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 6 signal features per 64-byte record and thresholds a logistic score.
 * Weights: int32 magic 0x314C4E41, int32 F; float32 mu[F], sd[F], w[F], b, off. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 6
#define MAGIC 0x314C4E41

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

static void feats(const unsigned char *b, int d, double *f) {
    double z[4096];
    if (d > 4096) d = 4096;
    double mean = 0.0;
    for (int i = 0; i < d; i++) { z[i] = b[i] * 8.0 / 255.0 - 4.0; mean += z[i]; }
    mean /= d;
    double icv = 0.0, icz = 0.0, var = 0.0;
    for (int i = 0; i < d; i++) {
        double ic = i - (d - 1) / 2.0;
        icv += ic * ic; icz += ic * (z[i] - mean); var += (z[i] - mean) * (z[i] - mean);
    }
    double a = icz / icv, b0 = mean - a * (d - 1) / 2.0;
    double f1 = 0.0, f2 = 0.0;
    for (int i = 0; i < d; i++) {
        double r = fabs(z[i] - (a * i + b0));
        if (r > f1) f1 = r;
        f2 += r * r;
    }
    f[0] = f1; f[1] = sqrt(f2 / d);
    double f3 = 0.0;
    for (int i = 1; i + 1 < d; i++) {
        double v = fabs(z[i + 1] - 2.0 * z[i] + z[i - 1]);
        if (v > f3) f3 = v;
    }
    f[2] = f3;
    double f4 = 0.0;
    for (int s = 8; s + 8 <= d; s++) {
        double m1 = 0.0, m2 = 0.0;
        for (int i = 0; i < 8; i++) { m1 += z[s - 8 + i]; m2 += z[s + i]; }
        double v = fabs(m1 / 8.0 - m2 / 8.0);
        if (v > f4) f4 = v;
    }
    f[3] = f4;
    double f5 = 0.0;
    int h = d / 2;
    for (int k = 1; k <= 6; k++) {
        double ar1 = 0.0, ai1 = 0.0, ar2 = 0.0, ai2 = 0.0;
        for (int i = 0; i < h; i++) {
            double c = cos(-2.0 * M_PI * k * i / h), s = sin(-2.0 * M_PI * k * i / h);
            ar1 += z[i] * c; ai1 += z[i] * s;
            ar2 += z[h + i] * c; ai2 += z[h + i] * s;
        }
        double v = fabs(hypot(ar1, ai1) / (h / 2.0) - hypot(ar2, ai2) / (h / 2.0));
        if (v > f5) f5 = v;
    }
    f[4] = f5;
    f[5] = sqrt(var / d);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf; memcpy(&nf, wb + 4, 4);
    if (nf != F || nw != 8 + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *par = (const float *)(wb + 8);
    const float *mu = par, *sd = par + F, *w = par + 2 * F;
    double bias = par[3 * F], off = par[3 * F + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, 64, f);
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = (s + off > 0.0) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```