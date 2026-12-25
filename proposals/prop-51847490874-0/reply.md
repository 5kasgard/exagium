```hypothesis
Family: label-resid — hand-engineered anomaly features (spike residual vs. 5-tap moving average, half-window mean shift, max step, per-half dominant DFT bin and bin-wise spectrum mismatch) fed to a logistic regression with a threshold tuned on the card's tuning split.
Why it should do well: the three anomaly types have huge signatures in these features (a +-8 sd spike is ~16 units vs. residual sd ~2; a +6 sd level shift makes half-means differ by ~12 vs. ~0.35 noise; a frequency change moves the half-window dominant bin and inflates the normalized spectrum difference), so ~8 z-scored features should be nearly linearly separable — well above label-linear's raw-byte table, which must learn the waveform shape implicitly. Failure mode: if the dev accuracy is not clearly above the majority floor (~0.895) and label-linear, the feature assumptions (plain noisy sinusoid, no trend) are wrong.
```

```python
"""label-resid: engineered anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy only)
Features per 64-byte window (decoded v = b*8/255 - 4):
 0 max|v - MA5(v)|   1 mean|v - MA5(v)|   2 |mean(v[32:])-mean(v[:32])|   3 max|v[i+1]-v[i]|
 4 |argmax P1 - argmax P2| (per-half DFT power, bins 1..15)  5 max_k |P2k-P1k|/(sqrt P1+sqrt P2+eps)
 6 (tot1-P1max)/tot1  7 (tot2-P2max)/tot2
Z-scored with train stats, full-batch Adam logistic (L2 1e-4, 4000 steps, seed-free).
Hyperparameter = decision threshold, chosen on the tuning split (last 20% of train.in, file order)
with a model trained on the first 80%, then the final model is retrained on all of train.
Weights: int32 magic 0x31415241, int32 nf; float32 mu[nf], inv_sd[nf], w[nf+1], logit_thr."""
import json, math, struct, sys

import numpy as np


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    pad = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    ma = (pad[:, 0:64] + pad[:, 1:65] + pad[:, 2:66] + pad[:, 3:67] + pad[:, 4:68]) / 5.0
    res = v - ma
    f0 = np.abs(res).max(1)
    f1 = np.abs(res).mean(1)
    f2 = np.abs(v[:, 32:].mean(1) - v[:, :32].mean(1))
    f3 = np.abs(np.diff(v, axis=1)).max(1)
    t = np.arange(32)
    ang = 2.0 * np.pi * np.outer(t, np.arange(1, 16)) / 32.0
    cs, sn = np.cos(ang), np.sin(ang)

    def spec(h):
        a = h @ cs
        b = h @ sn
        return a * a + b * b

    P1, P2 = spec(v[:, :32]), spec(v[:, 32:])
    d1, d2 = P1.argmax(1), P2.argmax(1)
    f4 = np.abs(d1 - d2).astype(np.float64)
    den = np.sqrt(P1) + np.sqrt(P2) + 1e-9
    f5 = (np.abs(P2 - P1) / den).max(1)
    tot1, tot2 = P1.sum(1), P2.sum(1)
    f6 = (tot1 - P1[np.arange(n), d1]) / (tot1 + 1e-9)
    f7 = (tot2 - P2[np.arange(n), d2]) / (tot2 + 1e-9)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)


def fit(F, y, iters=4000, lr=0.05, l2=1e-4):
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Zc = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(Zc.shape[1])
    m = np.zeros_like(w)
    v2 = np.zeros_like(w)
    for t in range(1, iters + 1):
        s = np.clip(Zc @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-s))
        g = Zc.T @ (p - y) / len(y) + l2 * w
        m = 0.9 * m + 0.1 * g
        v2 = 0.999 * v2 + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
    return w, mu, sd


def score(F, w, mu, sd):
    Z = (F - mu) / sd
    return np.clip(Z @ w[:-1] + w[-1], -60, 60)


def best_logit(s, y):
    order = np.argsort(s, kind="stable")
    ss, yy = s[order], y[order]
    cands = [ss[0] - 1.0]
    cands += [(ss[i] + ss[i + 1]) / 2.0 for i in range(len(ss) - 1) if ss[i + 1] > ss[i]]
    cands += [ss[-1] + 1.0]
    best_a, best_t = -1.0, cands[0]
    for thr in cands:  # ascending order -> strict > keeps smallest threshold on ties
        pred = (ss >= thr).astype(np.int64)
        a = float((pred == yy).mean())
        if a > best_a:
            best_a, best_t = a, thr
    return best_t


def main():
    json.load(open(sys.argv[1]))
    Xr, Kr = records(sys.argv[2]), records(sys.argv[3])
    X = np.frombuffer(b"".join(Xr), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in Kr], dtype=np.int64)
    n = len(y)
    ncut = n - n // 5  # tuning split = last 20%, file order
    F = feats(X)
    w0, mu0, sd0 = fit(F[:ncut], y[:ncut])
    thr = best_logit(score(F[ncut:], w0, mu0, sd0), y[ncut:])
    w, mu, sd = fit(F, y)  # final model on all of train, threshold from tuning split
    nf = F.shape[1]
    out = struct.pack("<2i", 0x31415241, nf)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads weights (magic 0x31415241, nf, mu[nf], inv_sd[nf], w[nf+1], logit_thr), computes the same
 * engineered features as train.py per 64-byte window, predicts 1 iff z-scored score >= logit_thr.
 * Output: one byte per record, the class index. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define HALF 32
#define BINS 15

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

static void features(const unsigned char *xb, double *f) {
    double v[D], res[D], ma;
    int i, j, k;
    for (i = 0; i < D; i++) v[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    double a0 = 0, a1 = 0, m1 = 0, m2 = 0, f0 = 0, f1 = 0, f3 = 0;
    for (i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > D - 1 ? D - 1 : i + 2;
        ma = 0;
        for (j = lo; j <= hi; j++) ma += v[j];
        ma /= (double)(hi - lo + 1);
        res[i] = v[i] - ma;
        double ar = fabs(res[i]);
        if (ar > f0) f0 = ar;
        f1 += ar;
        if (i < HALF) m1 += v[i]; else m2 += v[i];
        if (i < D - 1) { double st = fabs(v[i + 1] - v[i]); if (st > f3) f3 = st; }
    }
    f1 /= (double)D;
    double f2 = fabs(m2 / HALF - m1 / HALF);
    /* per-half DFT power, bins 1..15 */
    double P[2][BINS];
    for (int h = 0; h < 2; h++) {
        const double *hh = h ? v + HALF : v;
        for (k = 1; k <= BINS; k++) {
            double a = 0, b = 0, w = 2.0 * M_PI * (double)k / (double)HALF;
            for (i = 0; i < HALF; i++) { a += hh[i] * cos(w * i); b += hh[i] * sin(w * i); }
            P[h][k - 1] = a * a + b * b;
        }
    }
    int d1 = 0, d2 = 0;
    double s1 = 0, s2 = 0, f5 = 0;
    for (k = 0; k < BINS; k++) {
        if (P[0][k] > P[0][d1]) d1 = k;
        if (P[1][k] > P[1][d2]) d2 = k;
        s1 += P[0][k]; s2 += P[1][k];
        double q = fabs(P[1][k] - P[0][k]) / (sqrt(P[0][k]) + sqrt(P[1][k]) + 1e-9);
        if (q > f5) f5 = q;
    }
    double f4 = fabs((double)(d1 - d2));
    double f6 = (s1 - P[0][d1]) / (s1 + 1e-9);
    double f7 = (s2 - P[1][d2]) / (s2 + 1e-9);
    f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3; f[4] = f4; f[5] = f5; f[6] = f6; f[7] = f7;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31415241 || nf < 1 || nf > 1024 ||
        nw != 8L + 4L * ((long)nf + nf + nf + 1 + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *isd = mu + nf;
    const float *w = isd + nf;
    float thr_f; memcpy(&thr_f, w + nf + 1, 4);
    double thr = (double)thr_f;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)nf);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, fv);
        double s = (double)w[nf];
        for (int j = 0; j < nf; j++) s += (double)w[j] * ((fv[j] - (double)mu[j]) * (double)isd[j]);
        unsigned char out = (s >= thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```