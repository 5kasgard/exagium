```hypothesis
Family: label-anofeat — hand-crafted time-series anomaly features (block means/stds of the z-scored
window, block energies of first differences, lag-1 autocorrelations of the whole/half windows, max
|second difference|, max |first difference|, tail fraction) fed to a class-weighted logistic model.
Why: label-linear must learn the feature extractors from raw bytes through a per-byte lookup table,
which is a poor inductive bias for temporal shapes; spikes, level shifts and frequency changes are
almost linearly separable in these ~32 engineered statistics. Class weighting plus a threshold folded
into the bias recovers accuracy lost to the 10%/90% imbalance. Inference is one 32-dot-product per
item, so ns/item should also beat label-linear's 64xW table walk. Failure mode: if dev accuracy of
this family is <= label-linear's, the sinusoid statistics do not separate the three anomaly types
and the family should be dropped.
```

```python
"""label-anofeat: engineered anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Hyper-parameters (positive-class weight, decision threshold) are chosen on the tuning split
(last 20% of train.in, file order), then the final model is trained on all of train.
Weights: int32 magic 0x414E4631, int32 nf, float32 mu[nf], sd[nf], W[nf], b (threshold folded in)."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.03, 1e-4, 256, 150
PWS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
THS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def _clean(v):
    if v != v or v > 1e4:
        return 1e4
    if v < -1e4:
        return -1e4
    return v


def features(x):
    mu = x.mean()
    sd = x.std()
    if sd < 1e-12:
        sd = 1e-12
    z = (x - mu) / sd
    d1 = np.diff(x)
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    f = [_clean(np.abs(d2).max() / sd), _clean(np.abs(d1).max() / sd)]
    for k in range(8):
        f.append(_clean(z[8 * k:8 * k + 8].mean()))
    for k in range(8):
        s = z[8 * k:8 * k + 8].std()
        f.append(_clean(s) if s > 1e-12 else 0.0)
    for k in range(9):
        seg = d1[7 * k:7 * k + 7]
        e = (seg * seg).mean()
        f.append(_clean(math.log(e + 1e-12)))

    def ac(a):
        a0 = a - a.mean()
        den = (a0 * a0).mean()
        if den < 1e-30:
            return 0.0
        return _clean((a0[:-1] * a0[1:]).mean() / den)

    f.append(ac(z))
    f.append(ac(z[:32]))
    f.append(ac(z[32:]))
    f.append(_clean(np.abs(z).max()))
    f.append(_clean((np.abs(z) > 2.5).mean()))
    return f


def design(X):
    xd = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    return np.array([features(xd[i]) for i in range(xd.shape[0])], dtype=np.float64)


def fit(F, y, pw, rng):
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    n, nf = Z.shape
    W = np.zeros(nf)
    b = 0.0
    mW = np.zeros(nf); vW = np.zeros(nf); mb = 0.0; vb = 0.0
    sw = np.where(y == 1, pw, 1.0)
    ssum = sw.sum()
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy, ww = Z[idx], y[idx], sw[idx]
            p = 1.0 / (1.0 + np.exp(-(zz @ W + b)))
            g = ww * (p - yy) / ww.sum()
            gW = Z[idx].T @ g + L2 * W
            gb = g.sum()
            t += 1
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = design(X)
    nt = n - n // 5  # tuning split = last 20%, file order
    Ftr, ytr, Ftu, ytu = F[:nt], y[:nt], F[nt:], y[nt:]

    best = (-1.0, None, None)
    for pw in PWS:
        rng = np.random.default_rng(SEED)
        mu, sd, W, b = fit(Ftr, ytr, pw, rng)
        s = ((Ftu - mu) / sd) @ W + b
        for th in THS:
            pred = (s > math.log(th / (1.0 - th))).astype(np.int64)
            acc = float((pred == ytu).mean())
            cand = (acc, -pw, -abs(th - 0.5))
            if cand > (best[0], -best[1] if best[1] else 0, -abs(best[2] - 0.5) if best[2] else 1) or best[1] is None:
                if best[1] is None or cand > best:
                    pass
                best = (acc, pw, th) if best[1] is None else (best if cand <= best else (acc, pw, th))
    acc, pw, th = best
    rng = np.random.default_rng(SEED)
    mu, sd, W, b = fit(F, y, pw, rng)
    b -= math.log(th / (1.0 - th))  # fold the tuned threshold into the bias
    out = struct.pack("<ii", MAGIC, len(mu))
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + W.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the same engineered features as train.py (double precision), then one logistic
 * dot product. Output: one byte per record, 1 = anomaly. Weights: magic 0x414E4631, int32 nf,
 * double mu[nf], sd[nf], W[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 32
#define MAGIC 0x414E4631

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

static double clip1e4(double v) {
    if (isnan(v) || v > 1e4) return 1e4;
    if (v < -1e4) return -1e4;
    return v;
}

static double ac(const double *a, int m) {
    double ma = 0.0;
    for (int i = 0; i < m; i++) ma += a[i];
    ma /= m;
    double den = 0.0, num = 0.0;
    for (int i = 0; i < m; i++) { double d = a[i] - ma; den += d * d; }
    den /= m;
    if (den < 1e-30) return 0.0;
    for (int i = 0; i + 1 < m; i++) num += (a[i] - ma) * (a[i + 1] - ma);
    num /= (m - 1);
    return clip1e4(num / den);
}

static void features(const unsigned char *b, double *f) {
    double x[64], z[64], mu = 0.0, sd = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = b[i] / 255.0 * 8.0 - 4.0; mu += x[i]; }
    mu /= 64.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mu; sd += d * d; }
    sd = sqrt(sd / 64.0);
    if (sd < 1e-12) sd = 1e-12;
    for (int i = 0; i < 64; i++) z[i] = (x[i] - mu) / sd;
    double d1[63], m2 = 0.0, m1 = 0.0;
    for (int i = 0; i + 1 < 64; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i + 2 < 64; i++) {
        double d2 = x[i + 2] - 2.0 * x[i + 1] + x[i];
        if (fabs(d2) > m2) m2 = fabs(d2);
    }
    for (int i = 0; i < 63; i++) if (fabs(d1[i]) > m1) m1 = fabs(d1[i]);
    int q = 0;
    f[q++] = clip1e4(m2 / sd);
    f[q++] = clip1e4(m1 / sd);
    for (int k = 0; k < 8; k++) {
        double s = 0.0;
        for (int i = 0; i < 8; i++) s += z[8 * k + i];
        f[q++] = clip1e4(s / 8.0);
    }
    for (int k = 0; k < 8; k++) {
        double s = 0.0, s2 = 0.0;
        for (int i = 0; i < 8; i++) { double d = z[8 * k + i]; s += d; s2 += d * d; }
        s /= 8.0; s2 = s2 / 8.0 - s * s;
        if (s2 < 0.0) s2 = 0.0;
        double v = sqrt(s2);
        f[q++] = (v > 1e-12) ? clip1e4(v) : 0.0;
    }
    for (int k = 0; k < 9; k++) {
        double e = 0.0;
        for (int i = 0; i < 7; i++) e += d1[7 * k + i] * d1[7 * k + i];
        e /= 7.0;
        f[q++] = clip1e4(log(e + 1e-12));
    }
    f[q++] = ac(z, 64);
    f[q++] = ac(z, 32);
    f[q++] = ac(z + 32, 32);
    double mz = 0.0; int tail = 0;
    for (int i = 0; i < 64; i++) {
        double a = fabs(z[i]);
        if (a > mz) mz = a;
        if (a > 2.5) tail++;
    }
    f[q++] = clip1e4(mz);
    f[q++] = clip1e4((double)tail / 64.0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int32_t nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != 8 + (long)nf * 8 * 3 + 8) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + nf;
    const double *W = sd + nf;
    double bias; memcpy(&bias, W + nf, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double s = bias;
        for (int j = 0; j < nf; j++) s += W[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```