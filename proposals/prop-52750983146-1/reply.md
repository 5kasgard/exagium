```hypothesis
Family: label-synthfeat — a cheap interpretable feature extractor + logistic regression, trained on the real labels
plus synthetic anomalies injected into training windows (spike ±8σ, level shift ±6σ, high-frequency component on the
second half), where σ is estimated per window from the second difference (noise scale from the generator's scale 2).
Features (19): half-mean difference, max |2nd difference|, max detrended residual (spike), linear-trend residual energy,
powers at k=1..12 cycles/window (catches frequency changes and residual energy after the dominant sinusoid),
clipped residual energy and its ratio to centered energy, and max adjacent 8-sample block energy jump.
Why: the three anomaly types each have a dedicated near-sufficient statistic, so a linear model on these features
trained with type-matched synthetic positives should approach the 0.988 frontier at a tiny fraction of its cost
(19 fixed features ≈ a few thousand instructions/item, vs 51793 for the best unnamed).
Failure mode: if frequency-change anomalies live at frequencies not represented by the k=1..12 bank or the injected
synthetics mismatch the generator, accuracy will stall near the 0.96–0.97 of conv/cnn families; then this family
does not beat label-linear and should be dropped.
```

```python
"""label-synthfeat: 19 hand features + logistic regression, with synthetic anomalies injected into
training windows (spike / level shift / frequency change) using a per-window noise scale estimated
from second differences. Deterministic: no RNG, IRLS with fixed iterations, numpy only.
python3 -s -P train.py card.json train.in train.key weights.bin
weights.bin: int32 magic 0x31464E41, int32 F; float32 mu[F], sd[F], w[F], b, thr."""
import json, math, struct, sys

import numpy as np

D, F, KF = 64, 19, 12
MAGIC = 0x31464E41
LAM, ITERS = 1.0, 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode(Xb):
    return Xb.astype(np.float64) / 255.0 * 8.0 - 4.0


def feats(X):
    n = X.shape[0]
    t = np.arange(D, dtype=np.float64)
    tc = t - (D - 1) / 2.0
    tcv = float(tc @ tc)
    ang = 2.0 * math.pi / D * np.outer(np.arange(1, KF + 1, dtype=np.float64), t)
    ct, st = np.cos(ang), np.sin(ang)
    f = np.empty((n, F), dtype=np.float64)
    f[:, 0] = X[:, 32:].mean(1) - X[:, :32].mean(1)
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    f[:, 1] = np.abs(d2).max(1)
    f[:, 2] = np.abs(X[:, 1:-1] - 0.5 * (X[:, :-2] + X[:, 2:])).max(1)
    mean = X.mean(1)
    slope = (X - mean[:, None]) @ tc / tcv
    f[:, 3] = ((X - mean[:, None] - slope[:, None] * tc) ** 2).mean(1)
    P = ((X @ ct.T) ** 2 + (X @ st.T) ** 2) / D
    f[:, 4:4 + KF] = P
    Ec = ((X - mean[:, None]) ** 2).mean(1)
    Pm = P.max(1)
    rc = np.clip(Ec - Pm, 0.0, None)
    f[:, 16] = rc
    f[:, 17] = np.where(Ec > 1e-12, rc / np.maximum(Ec, 1e-12), 0.0)
    Eb = (X.reshape(n, 8, 8) ** 2).mean(2)
    f[:, 18] = np.abs(np.diff(Eb, axis=1)).max(1)
    return f


def sigma_of(X):
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    sw = np.sqrt((d2 ** 2).mean(1) / 6.0)
    return float(np.median(sw))


def synth(X, sigma):
    n = X.shape[0]
    t = np.arange(D, dtype=np.float64)
    out, ys = [], []
    for v in range(3):
        Xc = X.copy()
        if v == 0:
            t0 = 8 + (np.arange(n) * 13 + 5) % 48
            sign = np.where((np.arange(n) + v) % 2 == 0, 1.0, -1.0)
            Xc[np.arange(n), t0] += 8.0 * sigma * sign
        elif v == 1:
            sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
            Xc[:, 32:] += 6.0 * sigma * sign[:, None]
        else:
            ph = (np.arange(n) % 8) / 8.0 * 2.0 * math.pi
            w = 6.0 * sigma * np.sin(2.0 * math.pi * 13.0 * t / D + ph[:, None])
            Xc[:, 32:] += w[:, 32:]
        out.append(Xc)
        ys.append(np.ones(n))
    return np.vstack(out), np.concatenate(ys)


def irls(Z, y, sw, lam):
    n = Z.shape[0]
    Zb = np.hstack([Z, np.ones((n, 1))])
    reg = np.full(Z.shape[1] + 1, lam)
    reg[-1] = 0.0
    w = np.zeros(Z.shape[1] + 1)
    for _ in range(ITERS):
        s = Zb @ w
        p = 1.0 / (1.0 + np.exp(-s))
        Wd = sw * p * (1.0 - p)
        g = Zb.T @ (sw * (p - y)) + reg * w
        H = Zb.T @ (Zb * Wd[:, None]) + np.diag(reg)
        w = w - np.linalg.solve(H + 1e-9 * np.eye(len(w)), g)
    return w


def fit(fx, y, mu, sd):
    Z = (fx - mu) / sd
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    sw = np.where(y == 1, n0 / max(n1, 1.0), 1.0)
    return irls(Z, y.astype(np.float64), sw, LAM)


def probs(fx, mu, sd, w):
    s = (fx - mu) / sd @ w[:-1] + w[-1]
    return 1.0 / (1.0 + np.exp(-s))


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    Xb = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = decode(Xb)
    n = X.shape[0]
    sig = sigma_of(X)

    # threshold on the card's tuning split: last 20% of train.in, file order
    cut = n - n // 5
    Xa, ya = X[:cut], y[:cut]
    Xs, ys = synth(Xa, sig)
    Fxa = np.vstack([feats(Xa), feats(Xs)])
    yall = np.concatenate([ya, ys.astype(np.int64)])
    muA = Fxa.mean(0)
    sdA = np.maximum(Fxa.std(0), 1e-12)
    wA = fit(Fxa, yall, muA, sdA)
    pt = probs(feats(X[cut:]), muA, sdA, wA)
    yt = y[cut:]
    best_thr, best_acc = 0.5, -1.0
    for thr in np.linspace(0.2, 0.8, 61):
        acc = float(((pt >= thr).astype(np.int64) == yt).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)

    # final model on all of train
    Xs, ys = synth(X, sig)
    Fal = np.vstack([feats(X), feats(Xs)])
    yal = np.concatenate([y, ys.astype(np.int64)])
    mu = Fal.mean(0)
    sd = np.maximum(Fal.std(0), 1e-12)
    w = fit(Fal, yal, mu, sd)

    out = struct.pack("<ii", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes() + struct.pack("<ff", float(w[-1]), best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-synthfeat: ./infer weights.bin in.rec N
 * 19 features per 64-byte window, standardized by stored mu/sd, logistic score, threshold from weights.
 * weights.bin: int32 magic 0x31464E41, int32 F; float32 mu[F], sd[F], w[F], b, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define KF 12
#define F 19
#define MAGIC 0x31464E41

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

static double ct[KF][D], st[KF][D];

static void init_tables(void) {
    for (int k = 0; k < KF; k++)
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * (double)(k + 1) * (double)t / (double)D;
            ct[k][t] = cos(a); st[k][t] = sin(a);
        }
}

static void features(const unsigned char *b, const double *mu, const double *sd,
                     const double *w, double bias, double thr, unsigned char *out) {
    double x[D], f[F];
    for (int j = 0; j < D; j++) x[j] = (double)b[j] / 255.0 * 8.0 - 4.0;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < 32; j++) { m1 += x[j]; m2 += x[j + 32]; }
    m1 /= 32.0; m2 /= 32.0;
    f[0] = m2 - m1;
    double mx2 = 0.0, mxs = 0.0;
    for (int j = 1; j < D - 1; j++) {
        double d2 = x[j - 1] - 2.0 * x[j] + x[j + 1];
        if (fabs(d2) > mx2) mx2 = fabs(d2);
        double sp = fabs(x[j] - 0.5 * (x[j - 1] + x[j + 1]));
        if (sp > mxs) mxs = sp;
    }
    f[1] = mx2; f[2] = mxs;
    double mean = 0.0, tcv = 0.0, dot = 0.0;
    for (int j = 0; j < D; j++) mean += x[j];
    mean /= (double)D;
    for (int j = 0; j < D; j++) {
        double tc = (double)j - (D - 1) / 2.0;
        tcv += tc * tc; dot += (x[j] - mean) * tc;
    }
    double slope = dot / tcv, e4 = 0.0, Ec = 0.0;
    for (int j = 0; j < D; j++) {
        double tc = (double)j - (D - 1) / 2.0;
        double r = x[j] - mean - slope * tc;
        e4 += r * r;
        double c = x[j] - mean;
        Ec += c * c;
    }
    f[3] = e4 / (double)D;
    Ec /= (double)D;
    double Pm = 0.0;
    for (int k = 0; k < KF; k++) {
        double A = 0.0, B = 0.0;
        for (int j = 0; j < D; j++) { A += x[j] * ct[k][j]; B += x[j] * st[k][j]; }
        double P = (A * A + B * B) / (double)D;
        f[4 + k] = P;
        if (P > Pm) Pm = P;
    }
    double rc = Ec - Pm; if (rc < 0.0) rc = 0.0;
    f[16] = rc;
    f[17] = Ec > 1e-12 ? rc / Ec : 0.0;
    double Eb[8], mxd = 0.0;
    for (int b8 = 0; b8 < 8; b8++) {
        double s = 0.0;
        for (int j = 0; j < 8; j++) s += x[b8 * 8 + j] * x[b8 * 8 + j];
        Eb[b8] = s / 8.0;
        if (b8 > 0) { double dd = fabs(Eb[b8] - Eb[b8 - 1]); if (dd > mxd) mxd = dd; }
    }
    f[18] = mxd;
    double s = bias;
    for (int j = 0; j < F; j++) {
        double sv = sd[j] > 1e-12 ? sd[j] : 1e-12;
        s += w[j] * (f[j] - mu[j]) / sv;
    }
    double p = 1.0 / (1.0 + exp(-s));
    *out = (p >= thr) ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, Fh;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&Fh, wb + 4, 4);
    if (magic != MAGIC || Fh != F || nw != 8 + (long)F * 12 + 8) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float bf, thrf;
    memcpy(&bf, wb + 8 + (long)F * 8 + (long)F * 4, 4);
    memcpy(&thrf, wb + 8 + (long)F * 8 + (long)F * 4 + 4, 4);
    double dm[F], ds[F], dw[F], db = bf, thr = thrf;
    for (int j = 0; j < F; j++) { dm[j] = mu[j]; ds[j] = sd[j]; dw[j] = w[j]; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_tables();
    unsigned char ob;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, dm, ds, dw, db, thr, &ob);
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```