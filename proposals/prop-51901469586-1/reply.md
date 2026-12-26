```hypothesis
Family: label-fex — handcrafted anomaly features + balanced linear scorer with tuned threshold.
The three injected anomaly types each have a near-sufficient statistic computable in O(d) from the
dequantized samples: a one-sample spike shows up as a large Laplacian (second difference) or jump;
a level shift shows up as a difference of half-window means; a frequency change changes local
roughness / zero-crossing rate between halves. A handful of such scalars, standardized and scored
by a class-balanced logistic model (positives are only ~9.5%), with the decision threshold chosen
on the card's tuning split to maximize accuracy, should beat the generic label-linear table model,
which must learn these same statistics through 64x256 lookup entries. Cost per item is a few
hundred float ops — far below label-linear's 64*W table lookups. Failure mode: if the injections
are shaped so that none of these statistics separate classes (e.g. spikes averaged over many
samples), tuning-split accuracy will sit at the majority floor and the family does not help.
```

```python
"""label-fex: handcrafted anomaly features + balanced linear scorer for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (on dequantized samples x[t] = b/255*8-4):
  0 max |Laplacian| (spike), 1 max |first difference|, 2 |mean(second half)-mean(first half)| (level shift),
  3 |roughness(second half)-roughness(first half)|, 4 |zero-crossings(second)-zero-crossings(first)|
  (frequency change), 5 std(x), 6 max|x|, 7 mean |second difference|.
Balanced full-batch gradient descent, L2, then accuracy-maximizing threshold on the tuning split
(last 20% of train records, file order). Export: magic 0x31464558, F; float32 mean[F], sd[F], w[F], b, thr."""
import json, struct, sys

import numpy as np

F = 8
ITERS, LR, L2 = 3000, 0.2, 1e-3
MAGIC = 0x31464558


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(B):
    # B: (n,64) uint8 -> (n,F) float64
    x = B.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = x.shape[0]
    d1 = np.abs(np.diff(x, axis=1))                       # (n,63)
    d2 = np.abs(x[:, 2:] - 0.5 * (x[:, 1:-1] + x[:, :-2]))  # Laplacian
    m1 = x[:, :32].mean(1); m2 = x[:, 32:].mean(1)
    r1 = d1[:, :32].mean(1); r2 = d1[:, 32:].mean(1)
    s1 = (x[:, :32][:, :-1] * x[:, :32][:, 1:] < 0).sum(1)
    s2 = (x[:, 32:][:, :-1] * x[:, 32:][:, 1:] < 0).sum(1)
    mu = x.mean(1)
    sd = x.std(1)
    out = np.stack([d2.max(1), d1.max(1), np.abs(m2 - m1), np.abs(r2 - r1),
                    np.abs(s2 - s1), sd, np.abs(x).max(1), d2.mean(1)], axis=1)
    assert out.shape == (n, F)
    return out


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    B = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, 64)
    n = len(y)
    ntune = n // 5                       # last 20%, file order
    nfit = n - ntune
    Xall = feats(B)
    mu, sd = Xall[:nfit].mean(0), Xall[:nfit].std(0)
    sd[sd == 0] = 1.0
    X = (Xall - mu) / sd
    Xf, yf = X[:nfit], y[:nfit]
    npos = max(1, int((yf == 1).sum())); nneg = max(1, int((yf == 0).sum()))
    wp = np.where(yf == 1, nfit / (2.0 * npos), nfit / (2.0 * nneg))
    w = np.zeros(F); b = 0.0
    for _ in range(ITERS):
        s = Xf @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - yf) * wp
        gw = Xf.T @ g / nfit + L2 * w
        gb = g.sum() / nfit
        w -= LR * gw
        b -= LR * gb
    # threshold on tuning split: maximize accuracy over midpoints of unique scores
    Xt, yt = X[nfit:], y[nfit:]
    sc = Xt @ w + b
    order = np.unique(sc)
    cands = np.concatenate([[order[0] - 1e-6], (order[:-1] + order[1:]) / 2.0, [order[-1] + 1e-6]])
    best_acc, best_thr = -1.0, 0.0
    for thr in cands:
        acc = ((sc > thr).astype(np.int64) == yt).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<2d", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fex: handcrafted anomaly features + linear scorer. ./infer weights.bin in.rec N
 * weights: int32 magic 0x31464558, int32 F; double mean[F], sd[F], w[F]; double b, thr.
 * Output record: one byte, 1 if score > thr else 0. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x58 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F != 8 || nw != 8 + (long)F * 8 * 3 + 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + F, *w = sd + F;
    double bias, thr;
    memcpy(&bias, w + F, 8); memcpy(&thr, w + F + 1, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double xs[64];
        for (int t = 0; t < 64; t++) xs[t] = r[t] / 255.0 * 8.0 - 4.0;
        double maxlap = 0.0, maxd1 = 0.0, sumlap = 0.0;
        double sum1 = 0, sum2 = 0, r1 = 0, r2 = 0, sumabs2 = 0;
        int z1 = 0, z2 = 0;
        for (int t = 1; t < 64; t++) {
            double d = fabs(xs[t] - xs[t - 1]);
            if (d > maxd1) maxd1 = d;
            if (t < 32) { r1 += d; sum1 += xs[t]; if (xs[t - 1] * xs[t] < 0) z1++; }
            else { r2 += d; sum2 += xs[t]; if (xs[t - 1] * xs[t] < 0) z2++; }
        }
        sum1 += xs[0];
        for (int t = 1; t < 63; t++) {
            double lap = fabs(xs[t + 1] - 0.5 * (xs[t] + xs[t - 1]));
            if (lap > maxlap) maxlap = lap;
            sumlap += lap; sumabs2 += lap;
        }
        double mean = 0, m2 = 0, maxa = 0;
        for (int t = 0; t < 64; t++) mean += xs[t];
        mean /= 64.0;
        for (int t = 0; t < 64; t++) {
            double dv = xs[t] - mean, a = fabs(xs[t]);
            m2 += dv * dv;
            if (a > maxa) maxa = a;
        }
        double f[8] = {maxlap, maxd1, fabs(sum2 / 32.0 - sum1 / 32.0),
                       fabs(r2 / 31.0 - r1 / 31.0), fabs((double)z2 - z1),
                       sqrt(m2 / 64.0), maxa, sumabs2 / 62.0};
        double s = bias;
        for (int j = 0; j < F; j++) s += (f[j] - mu[j]) / sd[j] * w[j];
        out1 = s > thr ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```