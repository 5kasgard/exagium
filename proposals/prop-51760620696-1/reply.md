```hypothesis
Family: label-stats — handcrafted anomaly statistics (residuals from a 5-tap smoother, first/second differences, half-window means and diff-energy ratio, counts beyond 3 sigma) z-scored and combined with per-byte lookup-table features under a shared softmax linear head, trained by full-batch Adam.
Why: the anomalies are defined by local structure (a single ±8 sd spike, a +6 sd level shift, a frequency change), which linear-on-raw-bytes (label-linear) must approximate with many per-position weights. Direct features expose spike magnitude, shift size and spectral change in a few parameters, so they should generalize from 4000 windows much better, while the per-byte tables keep the raw linear capacity.
Inference cost: 64 table lookups + ~150 flops per item — same order as label-linear, still far below majority baseline cost concerns.
Falsification: if dev accuracy of label-stats is <= label-linear's dev accuracy, the features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-stats: handcrafted anomaly statistics + per-byte tables + softmax linear head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (18, double, fixed op order, mirrored bitwise in infer.c): window mean/std; max, mean, std of
residuals from a 5-tap moving average; count of |residual| > 3*rsd; second-largest |residual|; max/mean/std
of first differences; max second difference; second-half minus first-half mean (and |.|); diff-energy ratio
(second half / first half); mean |diff| per half; range; max |diff| in second half.
Model: score[c] = b[c] + sum_j T[j][x[j]][c] + sum_k Ws[k][c]*z_k, z = (f - mu)/sd. Full-batch Adam,
L2 1e-5, 500 steps. Score offset for class 1 tuned ONLY on the tuning split (last 20% of train.in, file
order), then the model is retrained on all of train with that offset.
Weights: int32 magic 0x53544131, d, F, C; float32 T[d][256][C], Ws[F][C], mu[F], sd[F], b[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, struct, sys

import numpy as np

MAGIC = 0x53544131
NF = 18
ITERS, LR, L2 = 500, 0.05, 1e-5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    x = [bi / 255.0 * 8.0 - 4.0 for bi in b]
    n = 64
    mean = 0.0
    for v in x:
        mean += v
    mean /= n
    var = 0.0
    for v in x:
        var += (v - mean) * (v - mean)
    var /= n
    std = math.sqrt(var)
    r = []
    for i in range(n):
        lo = i - 2 if i >= 2 else 0
        hi = i + 2 if i <= n - 3 else n - 1
        s = 0.0
        for k in range(lo, hi + 1):
            s += x[k]
        s /= (hi - lo + 1)
        r.append(x[i] - s)
    a1 = a2 = 0.0
    mabs = 0.0
    rv = 0.0
    for v in r:
        av = -v if v < 0 else v
        mabs += av
        rv += v * v
        if av > a1:
            a2 = a1
            a1 = av
        elif av > a2:
            a2 = av
    rsd = math.sqrt(rv / n)
    cnt = 0
    for v in r:
        av = -v if v < 0 else v
        if av > 3.0 * rsd:
            cnt += 1
    d1 = [x[i + 1] - x[i] for i in range(n - 1)]
    amaxd = 0.0
    mabsd = 0.0
    dv = 0.0
    e1 = 0.0
    e2 = 0.0
    for i, v in enumerate(d1):
        av = -v if v < 0 else v
        mabsd += av
        dv += v * v
        if av > amaxd:
            amaxd = av
        if i < 32:
            e1 += v * v
        else:
            e2 += v * v
    dsd = math.sqrt(dv / len(d1))
    d2max = 0.0
    for i in range(n - 2):
        v = x[i + 2] - 2.0 * x[i + 1] + x[i]
        av = -v if v < 0 else v
        if av > d2max:
            d2max = av
    sh = 0.0
    sl = 0.0
    for i in range(32):
        sh += x[i]
    for i in range(32, n):
        sl += x[i]
    lm = sl / 32.0 - sh / 32.0
    ratio = e2 / (e1 + 1e-9)
    m1 = 0.0
    for i in range(1, 33):
        m1 += abs(x[i] - x[i - 1])
    m1 /= 32.0
    m2 = 0.0
    for i in range(33, n):
        m2 += abs(x[i] - x[i - 1])
    m2 /= 31.0
    mx = x[0]
    mn = x[0]
    for v in x:
        if v > mx:
            mx = v
        if v < mn:
            mn = v
    md2h = 0.0
    for i in range(32, len(d1)):
        av = -d1[i] if d1[i] < 0 else d1[i]
        if av > md2h:
            md2h = av
    return [mean, std, a1, mabs / n, rsd, float(cnt), a2, amaxd, mabsd / len(d1), dsd,
            d2max, lm, -lm if lm < 0 else lm, ratio, m1, m2, mx - mn, md2h]


def fit(X, y, Fr, d, C):
    n = len(y)
    pos = float((y == 1).sum())
    mu = Fr.mean(axis=0)
    sd = Fr.std(axis=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    Zs = (Fr - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    T = np.zeros((d, 256, C))
    Ws = np.zeros((NF, C))
    b = np.zeros(C)
    if C == 2:
        b[0] = math.log((n - pos) / n)
        b[1] = math.log(pos / n)
    mT, vT = np.zeros_like(T), np.zeros_like(T)
    mW, vW = np.zeros_like(Ws), np.zeros_like(Ws)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    bcs = [np.bincount(X[:, j], minlength=256) for j in range(d)]
    for t in range(1, ITERS + 1):
        Tb = np.zeros((n, C))
        for j in range(d):
            Tb += T[j][X[:, j]]
        P = Zs @ Ws + Tb + b
        P = P - P.max(axis=1, keepdims=True)
        P = np.exp(P)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Zs.T @ G + L2 * Ws
        gb = G.sum(axis=0)
        gT = np.empty_like(T)
        for j in range(d):
            for c in range(C):
                gT[j, :, c] = np.bincount(X[:, j], weights=G[:, c], minlength=256) + L2 * T[j, :, c]
        mT = 0.9 * mT + 0.1 * gT; vT = 0.999 * vT + 0.001 * gT * gT
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        T -= LR * (mT / (1 - 0.9 ** t)) / (np.sqrt(vT / (1 - 0.999 ** t)) + 1e-8)
        Ws -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return T, Ws, b, mu, sd


def scores(X, Fr, T, Ws, b, mu, sd):
    Zs = (Fr - mu) / sd
    S = Zs @ Ws
    for j in range(X.shape[1]):
        S += T[j][X[:, j]]
    return S + b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    recs = records(sys.argv[2])
    keys = records(sys.argv[3])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([k[0] for k in keys], dtype=np.int64)
    n = len(y)
    Fr = np.array([feats(r) for r in recs])  # (n, 18) float64, fixed op order
    ntr = n * 4 // 5  # tuning split = last 20% by file order
    Tt, Wt, bt, mut, sdt = fit(X[:ntr], y[:ntr], Fr[:ntr], d, C)
    st = scores(X[ntr:], Fr[ntr:], Tt, Wt, bt, mut, sdt)
    s1 = st[:, 1] - st[:, 0]
    yt = y[ntr:]
    best_off, best_acc = 0.0, -1.0
    for oi in range(-150, 151):
        off = oi / 100.0
        acc = float(((s1 + off > 0.0) == (yt == 1)).mean())
        if acc > best_acc:
            best_acc, best_off = acc, off
    T, Ws, b, mu, sd = fit(X, y, Fr, d, C)  # final model on all of train
    b = b.copy()
    b[1] += best_off
    out = struct.pack("<4i", MAGIC, d, NF, C)
    out += T.astype("<f4").tobytes()
    out += Ws.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stats: ./infer weights.bin in.rec N
 * Input records are d bytes; output is one byte, class 1 if (score1 - score0) > 0.
 * Weights: int32 magic 0x53544131, d, F, C; float32 T[d][256][C], Ws[F][C], mu[F], sd[F], b[C].
 * Features are computed in double with exactly the op order of train.py's feats(). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NF 18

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

static void feats(const unsigned char *bb, double *f) {
    double x[64], r[64], d1[63];
    int n = 64, i, k;
    for (i = 0; i < n; i++) x[i] = (double)bb[i] / 255.0 * 8.0 - 4.0;
    double mean = 0.0;
    for (i = 0; i < n; i++) mean += x[i];
    mean /= n;
    double var = 0.0;
    for (i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= n;
    double std = sqrt(var);
    for (i = 0; i < n; i++) {
        int lo = i >= 2 ? i - 2 : 0;
        int hi = i <= n - 3 ? i + 2 : n - 1;
        double s = 0.0;
        for (k = lo; k <= hi; k++) s += x[k];
        s /= (double)(hi - lo + 1);
        r[i] = x[i] - s;
    }
    double a1 = 0.0, a2 = 0.0, mabs = 0.0, rv = 0.0;
    for (i = 0; i < n; i++) {
        double av = r[i] < 0 ? -r[i] : r[i];
        mabs += av; rv += r[i] * r[i];
        if (av > a1) { a2 = a1; a1 = av; } else if (av > a2) { a2 = av; }
    }
    double rsd = sqrt(rv / n);
    int cnt = 0;
    for (i = 0; i < n; i++) {
        double av = r[i] < 0 ? -r[i] : r[i];
        if (av > 3.0 * rsd) cnt++;
    }
    double amaxd = 0.0, mabsd = 0.0, dv = 0.0, e1 = 0.0, e2 = 0.0;
    for (i = 0; i < n - 1; i++) {
        d1[i] = x[i + 1] - x[i];
        double av = d1[i] < 0 ? -d1[i] : d1[i];
        mabsd += av; dv += d1[i] * d1[i];
        if (av > amaxd) amaxd = av;
        if (i < 32) e1 += d1[i] * d1[i]; else e2 += d1[i] * d1[i];
    }
    double dsd = sqrt(dv / 63.0);
    double d2max = 0.0;
    for (i = 0; i < n - 2; i++) {
        double v = x[i + 2] - 2.0 * x[i + 1] + x[i];
        double av = v < 0 ? -v : v;
        if (av > d2max) d2max = av;
    }
    double sh = 0.0, sl = 0.0;
    for (i = 0; i < 32; i++) sh += x[i];
    for (i = 32; i < n; i++) sl += x[i];
    double lm = sl / 32.0 - sh / 32.0;
    double ratio = e2 / (e1 + 1e-9);
    double m1 = 0.0;
    for (i = 1; i <= 32; i++) m1 += fabs(x[i] - x[i - 1]);
    m1 /= 32.0;
    double m2 = 0.0;
    for (i = 33; i < n; i++) m2 += fabs(x[i] - x[i - 1]);
    m2 /= 31.0;
    double mx = x[0], mn = x[0];
    for (i = 0; i < n; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    double md2h = 0.0;
    for (i = 32; i < 63; i++) {
        double av = d1[i] < 0 ? -d1[i] : d1[i];
        if (av > md2h) md2h = av;
    }
    f[0] = mean; f[1] = std; f[2] = a1; f[3] = mabs / n; f[4] = rsd; f[5] = (double)cnt;
    f[6] = a2; f[7] = amaxd; f[8] = mabsd / 63.0; f[9] = dsd; f[10] = d2max; f[11] = lm;
    f[12] = lm < 0 ? -lm : lm; f[13] = ratio; f[14] = m1; f[15] = m2; f[16] = mx - mn; f[17] = md2h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, F, C;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x53544131 || d < 1 || d > 4096 || F != NF || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16 + 4L * ((long)d * 256 * C + (long)F * C + 2L * F + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *T = (float *)(wb + 16);
    float *Ws = T + (long)d * 256 * C;
    float *mu = Ws + (long)F * C;
    float *sd = mu + F;
    float *b = sd + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double acc[256];
        for (int c = 0; c < C; c++) acc[c] = (double)b[c];
        for (int j = 0; j < d; j++)
            for (int c = 0; c < C; c++)
                acc[c] += (double)T[((long)j * 256 + xi[j]) * C + c];
        double f[NF];
        feats(xi, f);
        for (int q = 0; q < NF; q++) {
            double z = (f[q] - (double)mu[q]) / (double)sd[q];
            for (int c = 0; c < C; c++) acc[c] += (double)Ws[(long)q * C + c] * z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```