```hypothesis
Family: label-sigfeat — a hand-crafted signal-feature classifier for anomaly windows. The three injected anomaly
types (spike, level shift, frequency change) are exactly captured by cheap deterministic features of the
dequantized 64-sample signal: spike → max/mean of 1st and 2nd differences and tail ratio; level shift →
half/quarter mean contrasts; frequency change → Goertzel band powers computed separately on the two 32-sample
halves (dominant-frequency index shift, half-band power ratios), plus global spectrum shape, trend/residual stats.
A small L2-regularized logistic head (class-weighted for the 10% positives) on ~36 standardized features should
beat label-linear, which must learn these difference/band filters from raw byte lookup tables; inference is a
single dot product, so cost per item stays low. Failure signature: dev accuracy not above the label-linear
number (or not above majority 0.895) — then the feature set does not separate the anomaly types and the family
should be dropped.
```

```python
"""label-sigfeat: hand-crafted signal features + logistic head for 64-sample byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread, numpy only)
Weights: int32 magic 0x53463131, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x53463131
SEED, ITERS, LR, W_POS = 1, 600, 0.05, 3.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = X.shape
    mu = X.mean(1)
    sd = X.std(1) + 1e-9
    z = (X - mu[:, None]) / sd[:, None]
    d1 = np.abs(np.diff(X, axis=1))
    d2 = np.abs(np.diff(X, 2, axis=1))
    q = d // 4
    qm = X.reshape(n, 4, q).mean(2)
    t = np.linspace(-1.0, 1.0, d)
    tc = t - t.mean()
    slope = (X * tc).sum(1) / (tc * tc).sum()
    res = X - mu[:, None] - slope[:, None] * tc
    F = [mu, sd, np.abs(X - mu[:, None]).max(1),
         d1.mean(1), d1.max(1), d2.mean(1), d2.max(1),
         d2.max(1) / (d2.mean(1) + 1e-6),
         (np.abs(z) > 3.0).mean(1),
         ((z * z) * ((z * z) > 1.0)).mean(1),
         np.abs(X[:, :d // 2].mean(1) - X[:, d // 2:].mean(1)),
         qm.max(1) - qm.min(1),
         slope, res.std(1)]
    for k in range(1, 9):  # global spectrum shape, N=64
        ang = 2.0 * np.pi * k * np.arange(d) / d
        p = (X * np.cos(ang)).sum(1) ** 2 + (X * np.sin(ang)).sum(1) ** 2
        F.append(np.log(p / d + 1e-9))
    P = np.zeros((n, 2, 6))  # half spectra, N=32
    for si, (a, b) in enumerate(((0, d // 2), (d // 2, d))):
        Xs = X[:, a:b]
        for k in range(1, 7):
            ang = 2.0 * np.pi * k * np.arange(d // 2) / (d // 2)
            P[:, si, k - 1] = (Xs * np.cos(ang)).sum(1) ** 2 + (Xs * np.sin(ang)).sum(1) ** 2
    for i in range(6):
        F.append(np.log(P[:, 0, i] + 1e-9))
        F.append(np.log(P[:, 1, i] + 1e-9))
    F.append(np.abs(P[:, 0].argmax(1) - P[:, 1].argmax(1)).astype(np.float64))
    F.append(np.log((P[:, 0].sum(1) + 1e-9) / (P[:, 1].sum(1) + 1e-9)))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(Xb)
    n, f = F.shape
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    W = np.zeros((f, C))
    b = np.zeros(C)
    sw = np.where(y == 1, W_POS, 1.0)
    m = np.zeros_like(W); v = np.zeros_like(W); mb = np.zeros(C); vb = np.zeros(C)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None] / sw.sum()
        gw = Z.T @ G
        gb = G.sum(0)
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, f, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N — features computed in C must mirror train.py.
 * Weights: int32 magic 0x53463131, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]. Output: 1 byte class. */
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

#define MAXD 64
#define MAXF 64

static void goertzel(const double *x, int n, int k, double *logp) {
    double c = 0.0, s = 0.0, ang = 2.0 * M_PI * k / n;
    double cs = cos(ang), sn = sin(ang);
    double cc = 1.0, ss = 0.0;
    for (int i = 0; i < n; i++) {
        c += x[i] * cc; s += x[i] * ss;
        double ncc = cc * cs - ss * sn, nss = cc * sn + ss * cs;
        cc = ncc; ss = nss;
    }
    *logp = log((c * c + s * s) / n + 1e-9);
}

/* feature count for d = 64 */
static int nfeats(int d) { return 14 + 8 + 12 + 2; }

static void compute_feats(const unsigned char *xb, int d, double *F) {
    double x[MAXD], z[MAXD];
    double mu = 0.0;
    for (int i = 0; i < d; i++) { x[i] = xb[i] * 8.0 / 255.0 - 4.0; mu += x[i]; }
    mu /= d;
    double sd = 0.0;
    for (int i = 0; i < d; i++) { z[i] = x[i] - mu; sd += z[i] * z[i]; }
    sd = sqrt(sd / d) + 1e-9;
    for (int i = 0; i < d; i++) z[i] = (x[i] - mu) / sd;
    int p = 0;
    double maxabs = 0, meand1 = 0, maxd1 = 0, meand2 = 0, maxd2 = 0;
    for (int i = 0; i < d; i++) if (fabs(x[i]) > maxabs) maxabs = fabs(x[i]);
    for (int i = 0; i + 1 < d; i++) {
        double v = fabs(x[i + 1] - x[i]);
        meand1 += v; if (v > maxd1) maxd1 = v;
    }
    meand1 /= (d - 1);
    for (int i = 0; i + 2 < d; i++) {
        double v = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        meand2 += v; if (v > maxd2) maxd2 = v;
    }
    meand2 /= (d - 2);
    double frac3 = 0.0, kurt = 0.0;
    for (int i = 0; i < d; i++) {
        double v = z[i] * z[i];
        if (fabs(z[i]) > 3.0) frac3 += 1.0;
        if (v > 1.0) kurt += v;
    }
    F[p++] = mu; F[p++] = sd; F[p++] = maxabs;
    F[p++] = meand1; F[p++] = maxd1; F[p++] = meand2; F[p++] = maxd2;
    F[p++] = maxd2 / (meand2 + 1e-6);
    F[p++] = frac3 / d; F[p++] = kurt / d;
    int h = d / 2, q = d / 4;
    double m1 = 0, m2 = 0, qm[4] = {0, 0, 0, 0};
    for (int i = 0; i < h; i++) m1 += x[i];
    for (int i = h; i < d; i++) m2 += x[i];
    m1 /= h; m2 /= h;
    for (int qi = 0; qi < 4; qi++) {
        for (int i = qi * q; i < (qi + 1) * q; i++) qm[qi] += x[i];
        qm[qi] /= q;
    }
    double qmin = qm[0], qmax = qm[0];
    for (int qi = 1; qi < 4; qi++) { if (qm[qi] < qmin) qmin = qm[qi]; if (qm[qi] > qmax) qmax = qm[qi]; }
    F[p++] = fabs(m1 - m2); F[p++] = qmax - qmin;
    double tc[MAXD], tc2 = 0, xtc = 0;
    for (int i = 0; i < d; i++) { tc[i] = -1.0 + 2.0 * i / (d - 1) - (-1.0 + 2.0 * (d - 1) / (2.0 * (d - 1))); }
    double tmean = 0.0;
    for (int i = 0; i < d; i++) tmean += tc[i];
    tmean /= d;
    for (int i = 0; i < d; i++) tc[i] -= tmean;
    for (int i = 0; i < d; i++) { tc2 += tc[i] * tc[i]; xtc += x[i] * tc[i]; }
    double slope = xtc / tc2;
    F[p++] = slope;
    double rs = 0.0;
    for (int i = 0; i < d; i++) { double r = x[i] - mu - slope * tc[i]; rs += r * r; }
    F[p++] = sqrt(rs / d);
    for (int k = 1; k <= 8; k++) goertzel(x, d, k, &F[p++]);      /* global spectrum */
    double P[2][6];
    for (int si = 0; si < 2; si++) {
        double xs[MAXD];
        int off = si * h;
        for (int i = 0; i < h; i++) xs[i] = x[off + i];
        for (int k = 1; k <= 6; k++) {
            double lp; goertzel(xs, h, k, &lp);
            P[si][k - 1] = exp(lp);  /* undo log: need raw power for argmax/ratio */
        }
    }
    for (int i = 0; i < 6; i++) {
        F[p++] = log(P[0][i] + 1e-9);
        F[p++] = log(P[1][i] + 1e-9);
    }
    int a0 = 0, a1 = 0; double s0 = 0, s1 = 0;
    for (int i = 0; i < 6; i++) { if (P[0][i] > P[0][a0]) a0 = i; if (P[1][i] > P[1][a1]) a1 = i; s0 += P[0][i]; s1 += P[1][i]; }
    F[p++] = fabs((double)(a0 - a1));
    F[p++] = log((s0 + 1e-9) / (s1 + 1e-9));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x53463131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 2 || d > MAXD || C < 1 || C > 256 || F < 1 || F > MAXF || F != nfeats(d) ||
        nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feats(xi, d, f);
        int best = 0;
        double bests = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            if (s > bests) { bests = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```