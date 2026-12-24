```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature + calibrated logistic scorer for fixed-length byte
windows. Instead of per-byte lookup tables (label-linear), we dequantize the 64 samples and extract 14 features
that directly match the three injection modes: max deviation from the window median and from a 5-tap moving
average (spike), first-half vs second-half mean gap (level shift), and second-difference energy, diff
autocorrelation and residual std (frequency change), plus robust scale-normalized diff stats. A weighted
logistic head (weighting positives to counter the 9.5% rate) is trained full-batch with Adam (fully
deterministic), and the decision threshold is tuned on the card's tuning split (last 20% of train.in) and
stored in the weights. Expect clearly higher dev accuracy than label-linear, since label-linear must learn
these derived statistics implicitly from byte tables; cost per item stays low (~14 features over 64 bytes).
Failure signature: dev accuracy at or below label-linear's, which would mean the injected anomalies are not
captured by window-level statistics and a learned per-byte model is genuinely needed.
```

```python
"""label-anofeat: hand-crafted window features + weighted logistic head + tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, seed-free
full-batch Adam). Features (14) on dequantized samples x = b*8/255 - 4: mean, sd, max|x-median|/sd,
max|d1|/sd, std(d1)/sd, max|d2|/std(d2), std(d2)/std(d1), |mean(first half)-mean(second half)|/sd,
lag-1 autocorr of d1, max|x-ma5|/sd, std(x-ma5)/sd, skew, kurtosis-3, max|d2|/sd.
Weights: int32 magic 0x31464541, F, C(=2); float32 fmu[F], fsd[F], W[F], b, thr_logit."""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

MAGIC = 0x31464541
ITERS, LR, L2 = 4000, 0.03, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    mu = X.mean(1)
    sd = X.std(1) + 1e-9
    med = np.median(X, 1)
    d = np.diff(X, axis=1)
    dsd = d.std(1) + 1e-9
    dd = np.diff(X, 2, axis=1)
    ddsd = dd.std(1) + 1e-9
    f = [mu, sd, np.abs(X - med[:, None]).max(1) / sd,
         np.abs(d).max(1) / sd, dsd / sd,
         np.abs(dd).max(1) / ddsd, ddsd / dsd,
         np.abs(X[:, :32].mean(1) - X[:, 32:].mean(1)) / sd]
    dv = d - d.mean(1, keepdims=True)
    f.append((dv[:, :-1] * dv[:, 1:]).sum(1) / (62 * d.var(1) + 1e-18))
    c = np.cumsum(X, 1)
    prev = np.concatenate([np.zeros((len(X), 1)), c[:, :-5]], 1)
    res = X[:, 4:] - (c[:, 4:] - prev) / 5.0
    f += [np.abs(res).max(1) / sd, res.std(1) / sd]
    z = (X - mu[:, None]) / sd[:, None]
    f += [(z ** 3).mean(1), (z ** 4).mean(1) - 3.0, np.abs(dd).max(1) / sd]
    return np.stack(f, 1)


def fit(F, y):
    n = len(y)
    npos = max(int(y.sum()), 1)
    nneg = n - npos
    w = np.where(y == 1, min(10.0, max(1.0, nneg / npos)), 1.0)
    W = np.zeros(F.shape[1])
    b = 0.0
    mW = vW = mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(F @ W + b)))
        g = w * (p - y)
        gW = F.T @ g / n + L2 * W
        gb = g.sum() / n
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def standardize(F):
    m = F.mean(0)
    s = F.std(0)
    s[s < 1e-12] = 1.0
    return (F - m) / s, m, s


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xb * 8.0 / 255.0 - 4.0
    n = len(y)
    n80 = n - n // 5  # tuning split: last 20% of train.in, file order

    # choose the threshold on the tuning split only
    Ft, mt, st = standardize(feats(X[:n80]))
    Wt, bt = fit(Ft, y[:n80])
    Fs = feats(X[n80:]) @ Wt + bt
    best_p, best_acc = 0.5, -1.0
    for p in np.arange(0.02, 0.61, 0.01):
        acc = ((Fs >= math.log(p / (1 - p))).astype(np.int64) == y[n80:]).mean()
        if acc > best_acc:
            best_acc, best_p = acc, float(p)
    thr = math.log(best_p / (1 - best_p))

    # final fit on all of train
    F, fm, fs = standardize(feats(X))
    W, b = fit(F, y)
    out = struct.pack("<3i", MAGIC, F.shape[1], 2)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 14 window features in double precision, z-scores them with stored stats, applies the
 * logistic weight vector and threshold, writes one byte (0/1) per record. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x31464541 || C != 2 || F < 1 || F > 1024 ||
        nw != 12 + 4L * (3L * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fm = (const float *)(wb + 12), *fs = fm + F, *W = fs + F;
    float bf, thrf;
    memcpy(&bf, W + F, 4); memcpy(&thrf, W + F + 1, 4);
    double b = bf, thr = thrf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], d[63], dd[62], res[60], srt[64];
        double m = 0, var = 0;
        for (int j = 0; j < 64; j++) { v[j] = r[j] * 8.0 / 255.0 - 4.0; m += v[j]; }
        m /= 64.0;
        for (int j = 0; j < 64; j++) var += (v[j] - m) * (v[j] - m);
        var /= 64.0;
        double sde = sqrt(var) + 1e-9;
        memcpy(srt, v, sizeof srt); qsort(srt, 64, sizeof(double), cmpd);
        double med = (srt[31] + srt[32]) / 2.0;
        double rmax = 0, dm = 0, dvar = 0, ddm = 0, ddvar = 0;
        for (int j = 0; j < 64; j++) { double a = fabs(v[j] - med); if (a > rmax) rmax = a; }
        for (int j = 0; j < 63; j++) { d[j] = v[j + 1] - v[j]; dm += d[j]; }
        dm /= 63.0;
        for (int j = 0; j < 63; j++) dvar += (d[j] - dm) * (d[j] - dm);
        dvar /= 63.0;
        double dsde = sqrt(dvar) + 1e-9;
        for (int j = 0; j < 62; j++) { dd[j] = d[j + 1] - d[j]; ddm += dd[j]; }
        ddm /= 62.0;
        for (int j = 0; j < 62; j++) ddvar += (dd[j] - ddm) * (dd[j] - ddm);
        ddvar /= 62.0;
        double ddsde = sqrt(ddvar) + 1e-9;
        double dmax = 0, ddmax = 0, ac = 0, gap;
        for (int j = 0; j < 63; j++) { double a = fabs(d[j]); if (a > dmax) dmax = a; }
        for (int j = 0; j < 62; j++) { double a = fabs(dd[j]); if (a > ddmax) ddmax = a; }
        for (int j = 0; j < 62; j++) ac += (d[j] - dm) * (d[j + 1] - dm);
        ac /= (62.0 * dvar + 1e-18);
        gap = 0; for (int j = 0; j < 32; j++) gap += v[j]; gap /= 32.0;
        { double g2 = 0; for (int j = 32; j < 64; j++) g2 += v[j]; gap -= g2 / 32.0; }
        double rm = 0, rvar = 0, resmax = 0;
        for (int j = 4; j < 64; j++) {
            double s = 0; for (int q = j - 4; q <= j; q++) s += v[q];
            res[j - 4] = v[j] - s / 5.0; rm += res[j - 4];
        }
        rm /= 60.0;
        for (int j = 0; j < 60; j++) {
            rvar += (res[j] - rm) * (res[j] - rm);
            double a = fabs(res[j]); if (a > resmax) resmax = a;
        }
        rvar /= 60.0;
        double sk = 0, ku = 0;
        for (int j = 0; j < 64; j++) {
            double z = (v[j] - m) / sde; sk += z * z * z; ku += z * z * z * z;
        }
        sk /= 64.0; ku = ku / 64.0 - 3.0;
        double f[14] = {m, sde, rmax / sde, dmax / sde, dsde / sde,
                        ddmax / ddsde, ddsde / dsde, fabs(gap) / sde, ac,
                        resmax / sde, sqrt(rvar) / sde, sk, ku, ddmax / sde};
        double s = b;
        for (int j = 0; j < F; j++) s += (double)W[j] * ((f[j] - (double)fm[j]) / (double)fs[j]);
        unsigned char out = (s >= thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```