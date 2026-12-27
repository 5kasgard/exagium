```hypothesis
Family: label-anofeat — a feature-based linear detector. Instead of per-byte lookup tables, extract six
detrended-signal features per 64-sample window (max |residual| from a linear fit, residual std, max first
difference, half-mean shift, residual zero-crossing rate, residual range) and train a weighted logistic
regression on them; the decision threshold is tuned on the card's tuning split (last 20% of train.in).
Why it should do well: the three injected anomaly types (spike, level shift, frequency change) each map
directly onto one of these features, so the model gets the right inductive bias from ~4000 examples with
~95/5 imbalance, where the per-byte linear table must learn time-position effects from scratch. The model
has only 7 parameters, so inference is far cheaper than any table model (no 64 table lookups per item).
A result showing it does not work: dev accuracy at or below the label-linear baseline, or dev accuracy
below the majority floor, would indicate the features fail to separate the anomaly types.
```

```python
"""label-anofeat: feature-based logistic anomaly detector for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (values v = x*8/255 - 4): max|residual| from a linear fit, residual std, max |diff(v)|,
|mean(v[32:]) - mean(v[:32])|, residual zero-crossing rate, residual range. Class-weighted logistic
regression (Adam, full batch, fixed iterations). Decision threshold tuned on the tuning split
(last 20% of train records in file order); model trained on all records.
Weights: int32 magic 0x31474546, int32 d, int32 nfeat, float32 mean[nf], sd[nf], w[nf], b, threshold."""
import json, struct, sys

import numpy as np

SEED = 1
NF = 6
ITERS = 3000
LR = 0.05


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    t = np.arange(X.shape[1], dtype=np.float64)
    tc = t - t.mean()
    tvar = (tc * tc).sum()
    b = (v * tc).sum(1) / tvar
    a = v.mean(1)
    r = v - (a[:, None] + b[:, None] * t)
    d = np.diff(v, axis=1)
    f1 = np.abs(r).max(1)
    f2 = r.std(1)
    f3 = np.abs(d).max(1)
    f4 = np.abs(v[:, v.shape[1] // 2:].mean(1) - v[:, :v.shape[1] // 2].mean(1))
    f5 = (np.diff(np.signbit(r), axis=1) != 0).sum(1) / float(X.shape[1] - 1)
    f6 = r.max(1) - r.min(1)
    return np.stack([f1, f2, f3, f4, f5, f6], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(NF + 1)
    # class weights: balance the rare positive class
    npos = y.sum()
    wpos = n / (2.0 * max(npos, 1.0))
    wneg = n / (2.0 * max(n - npos, 1.0))
    cw = np.where(y > 0, wpos, wneg)
    m = np.zeros(NF + 1)
    v2 = np.zeros(NF + 1)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (cw * (p - y)) / n
        m = 0.9 * m + 0.1 * g
        v2 = 0.999 * v2 + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
    # threshold tuned on tuning split (last 20% in file order)
    p_all = 1.0 / (1.0 + np.exp(-(Z @ w)))
    ts = int(n * 0.8)
    pt, yt = p_all[ts:], y[ts:]
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.01, 1.0, 0.01):
        acc = ((pt >= thr).astype(np.float64) == yt).mean()
        if acc > best_acc + 1e-12:
            best_acc, best_thr = acc, thr
    W = w[:NF]
    b = w[NF]
    out = struct.pack("<iii", 0x31474546, X.shape[1], NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<ff", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x31474546, d, nfeat, mean[nf], sd[nf], w[nf], b, threshold), computes the same
 * six detrended features per 64-byte window as train.py, and writes one class byte per record. */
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
    if (nw < 12 || wb[0] != 0x46 || wb[1] != 0x45 || wb[2] != 0x47 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, nf;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (nf < 1 || nf > 64 || nw != 12L + 4L * (3L * nf + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf, *w = sd + nf;
    float bf, thr;
    memcpy(&bf, w + nf, 4); memcpy(&thr, w + nf + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double t[64], f[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int n = d;
        double sum = 0.0, stc = 0.0;
        for (int j = 0; j < n; j++) { t[j] = j; sum += xi[j] * (8.0 / 255.0) - 4.0; }
        double tm = (n - 1) / 2.0;
        double mean = sum / n;
        double tvar = 0.0, cov = 0.0;
        for (int j = 0; j < n; j++) { double v = xi[j] * (8.0 / 255.0) - 4.0; tvar += (t[j] - tm) * (t[j] - tm); cov += v * (t[j] - tm); }
        double a = mean, b = cov / tvar;
        double rmax = -1e30, rmin = 1e30, rsum = 0.0, rsq = 0.0, f1 = 0.0;
        int zc = 0, prevneg = 0;
        for (int j = 0; j < n; j++) {
            double v = xi[j] * (8.0 / 255.0) - 4.0;
            f[j] = v - (a + b * t[j]);
            if (f[j] > rmax) rmax = f[j];
            if (f[j] < rmin) rmin = f[j];
            double af = f[j] > 0 ? f[j] : -f[j];
            if (af > f1) f1 = af;
            rsum += f[j]; rsq += f[j] * f[j];
            int neg = f[j] < 0;
            if (j > 0 && neg != prevneg) zc++;
            prevneg = neg;
        }
        double rmean = rsum / n, f2 = 0.0;
        for (int j = 0; j < n; j++) { double e = f[j] - rmean; f2 += e * e; }
        f2 = sqrt(f2 / n);
        double f3 = 0.0;
        for (int j = 1; j < n; j++) {
            double dd = (xi[j] * (8.0 / 255.0) - 4.0) - (xi[j - 1] * (8.0 / 255.0) - 4.0);
            if (dd < 0) dd = -dd;
            if (dd > f3) f3 = dd;
        }
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < n / 2; j++) { m1 += xi[j] * (8.0 / 255.0) - 4.0; m2 += xi[n / 2 + j] * (8.0 / 255.0) - 4.0; }
        m1 /= (n / 2); m2 /= (n - n / 2);
        double f4 = m2 - m1; if (f4 < 0) f4 = -f4;
        double fv[64];
        fv[0] = f1; fv[1] = f2; fv[2] = f3; fv[3] = f4;
        fv[4] = (double)zc / (double)(n - 1);
        fv[5] = rmax - rmin;
        double z = bf;
        for (int j = 0; j < nf; j++) z += w[j] * ((fv[j] - mu[j]) / sd[j]);
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p >= (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```