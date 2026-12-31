```hypothesis
Family: label-anofeat-net — a deterministic engineered-feature network for anomaly windows. Instead of
learning raw-byte filters, it extracts ~26 cheap, physically-motivated statistics per 64-sample window
(spike score vs median-filter residual, best-split level shift, per-half spectral energies and dominant
frequencies, spectral cosine distance, best-global-sinusoid residual, roughness), standardizes them, and
trains a small ReLU net (26-8-2) with class-weighted softmax via Adam. The decision threshold and class
weight are tuned on the card's tuning split (last 20% of train.in), then the net is retrained on all of
train. The three injected anomaly types (spike, level shift, frequency change) map directly onto these
features, so a tiny model should approach the 0.988 frontier at a few thousand instructions per item —
beating label-linear's raw-byte tables, which must discover these statistics itself. If dev accuracy
does not beat label-linear (or clearly exceed ~0.97) the hypothesis is wrong: the features, not capacity,
are the bottleneck.
```

```python
"""Engineered-feature network (label-anofeat-net) for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: spike/median-filter residual, best-split level shift, per-half spectra + dominant frequencies,
spectral cosine distance, best-global-sinusoid residual, roughness, autocorr. 26-8 ReLU-2 net, class-weighted
softmax, Adam. pos_weight and decision threshold tuned on tuning split (last 20% of train.in, file order),
then retrained on all of train.
Weights: int32 magic 0x414E4631, F, H, C=2; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C], thr."""
import json, math, struct, sys

import numpy as np

SEED, H, STEPS, LR, L2 = 1, 8, 4000, 0.02, 1e-4
PW_GRID = (1.0, 3.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n,64) float64 decoded samples -> (n,F) features."""
    n = X.shape[0]
    F = []
    idx32 = np.arange(32.0)
    idx64 = np.arange(64.0)
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std() + 1e-9
        f = [mu, sd]
        d = np.diff(x)
        f += [np.abs(d).max(), np.abs(d).mean(), d.std(), np.abs(d).max() / sd]
        d2 = np.diff(d)
        f += [np.abs(d2).max()]
        m = np.empty(64)
        for t in range(64):
            lo, hi = max(0, t - 2), min(64, t + 3)
            m[t] = np.median(x[lo:hi])
        r = x - m
        ar = np.sort(np.abs(r))[::-1]
        f += [ar[0], ar[1], ar[0] / sd, np.abs(r).mean()]
        best, bt = 0.0, 8
        for t in range(8, 57):
            s = abs(x[:t].mean() - x[t:].mean()) * math.sqrt(t * (64.0 - t) / 64.0)
            if s > best:
                best, bt = s, t
        f += [best / sd, bt / 64.0]
        e1 = np.empty(15); e2 = np.empty(15)
        for k in range(1, 16):
            c = np.cos(2 * np.pi * k * idx32 / 32.0); s = np.sin(2 * np.pi * k * idx32 / 32.0)
            e1[k - 1] = (x[:32] @ c) ** 2 + (x[:32] @ s) ** 2
            e2[k - 1] = (x[32:] @ c) ** 2 + (x[32:] @ s) ** 2
        g1, g2 = int(e1.argmax()), int(e2.argmax())
        f += [g1, g2, abs(g1 - g2) / 15.0]
        num = np.sqrt(e1 * e2).sum()
        den = math.sqrt((e1 * e1).sum() * (e2 * e2).sum()) + 1e-9
        f += [1.0 - num / den]
        s1 = np.sqrt(e1).sum(); s2 = np.sqrt(e2).sum()
        h1 = np.sqrt(e1[4:]).sum(); h2 = np.sqrt(e2[4:]).sum()
        f += [h1 / (s1 + 1e-9), h2 / (s2 + 1e-9), h1 / (h1 + h2 + 1e-9)]
        bestp, bk, ba, bb = 0.0, 1, 0.0, 0.0
        for k in range(1, 16):
            c = np.cos(2 * np.pi * k * idx64 / 64.0); s = np.sin(2 * np.pi * k * idx64 / 64.0)
            a = x @ c; b = x @ s
            p = a * a + b * b
            if p > bestp:
                bestp, bk, ba, bb = p, k, a, b
        v = x - mu
        f += [bestp / ((v * v).sum() * 32.0 + 1e-9), bk / 15.0]
        c = np.cos(2 * np.pi * bk * idx64 / 64.0); s = np.sin(2 * np.pi * bk * idx64 / 64.0)
        resid = v - (ba * c + bb * s) * (2.0 / 64.0)
        f += [np.abs(resid).max() / sd, resid.std() / sd]
        xp = np.concatenate([x[:1], x, x[-1:]])
        m3 = (xp[:-2] + xp[1:-1] + xp[2:]) / 3.0
        f += [np.abs(x - m3).max() / sd]
        f += [(d[:-1] * d[1:]).mean() / (d.std() ** 2 + 1e-9)]
        F.append(f)
    return np.array(F, dtype=np.float64)


def train_net(Z, y, pw, rng):
    n, k = Z.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(2)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    w = np.where(y == 1, pw, 1.0)
    w = w / w.sum()
    Y = np.zeros((n, 2)); Y[np.arange(n), y] = 1.0
    for t in range(1, STEPS + 1):
        a = Z @ W1 + b1
        hn = np.maximum(a, 0.0)
        S = hn @ W2 + b2
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * w[:, None]
        ga = (G @ W2.T) * (a > 0)
        grads = [Z.T @ ga + L2 * W1, ga.sum(0), hn.T @ G + L2 * W2, G.sum(0)]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= LR * m / (1 - 0.9 ** t) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def scores(params, Z):
    W1, b1, W2, b2 = params
    hn = np.maximum(Z @ W1 + b1, 0.0)
    S = hn @ W2 + b2
    return S[:, 1] - S[:, 0]


def best_thr(sc, y):
    order = np.argsort(sc, kind="stable")
    s = sc[order]; yy = y[order]
    n = len(yy); P = int(yy.sum())
    tp = P
    best = P / n; thr = s[0] - 1e-6
    for i in range(n):
        if yy[i] == 1:
            tp -= 1
        acc = (tp + (i + 1 - (P - tp))) / n
        if acc > best:
            best = acc; thr = s[i]
    return thr


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    ntr = n - n // 5  # tuning split = last 20%, file order
    rng = np.random.default_rng(SEED)
    Ftr = feats(X[:ntr]); ytr = y[:ntr]
    Ftu = feats(X[ntr:]); ytu = y[ntr:]
    mu0 = Ftr.mean(0); sd0 = Ftr.std(0) + 1e-9
    Ztr = (Ftr - mu0) / sd0
    Ztu = (Ftu - mu0) / sd0
    best = (-1.0, 1.0, 0.0)
    for pw in PW_GRID:
        p = train_net(Ztr, ytr, pw, np.random.default_rng(SEED))
        sc = scores(p, Ztu)
        thr = best_thr(sc, ytu)
        acc = float((((sc > thr).astype(np.int64)) == ytu).mean())
        if acc > best[0]:
            best = (acc, pw, thr)
    _, pw, thr = best
    F = feats(X); mu = F.mean(0); sd = F.std(0) + 1e-9
    Z = (F - mu) / sd
    params = train_net(Z, y, pw, np.random.default_rng(SEED))
    W1, b1, W2, b2 = params
    nf = Z.shape[1]
    out = struct.pack("<4i", 0x414E4631, nf, H, 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Engineered-feature network for 64-byte anomaly windows: ./infer weights.bin in.rec N
 * Output record: one byte, 1 if margin s1-s0 > threshold else 0. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF_MAX 64
#define D 64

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feats(const unsigned char *bytes, const double *mu, const double *sd, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = bytes[i] * (8.0 / 255.0) - 4.0;
    double m = 0; for (int i = 0; i < D; i++) m += x[i]; m /= D;
    double v = 0; for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m);
    double s = sqrt(v / D) + 1e-9;
    int n = 0;
    f[n++] = m; f[n++] = s;
    double d[D - 1], suma = 0, maxa = 0, meand = 0;
    for (int i = 0; i < D - 1; i++) {
        d[i] = x[i + 1] - x[i];
        double a = fabs(d[i]); suma += a; if (a > maxa) maxa = a;
        meand += d[i];
    }
    meand /= (D - 1);
    double vd = 0;
    for (int i = 0; i < D - 1; i++) vd += (d[i] - meand) * (d[i] - meand);
    vd = sqrt(vd / (D - 1));
    f[n++] = maxa; f[n++] = suma / (D - 1); f[n++] = vd; f[n++] = maxa / s;
    double maxd2 = 0;
    for (int i = 0; i < D - 2; i++) { double a = fabs(d[i + 1] - d[i]); if (a > maxd2) maxd2 = a; }
    f[n++] = maxd2;
    double med[D], absr[D];
    for (int i = 0; i < D; i++) {
        double w[5]; int c = 0;
        for (int t = (i >= 2 ? i - 2 : 0); t <= (i <= D - 3 ? i + 2 : D - 1); t++) w[c++] = x[t];
        qsort(w, c, sizeof(double), cmpd);
        med[i] = (c % 2) ? w[c / 2] : 0.5 * (w[c / 2 - 1] + w[c / 2]);
    }
    double top1 = 0, top2 = 0, sumr = 0;
    for (int i = 0; i < D; i++) {
        double a = fabs(x[i] - med[i]); absr[i] = a; sumr += a;
        if (a > top1) { top2 = top1; top1 = a; } else if (a > top2) top2 = a;
    }
    f[n++] = top1; f[n++] = top2; f[n++] = top1 / s; f[n++] = sumr / D;
    double pre[D + 1]; pre[0] = 0;
    for (int i = 0; i < D; i++) pre[i + 1] = pre[i] + x[i];
    double best = 0; int bt = 8;
    for (int t = 8; t <= 56; t++) {
        double l = pre[t] / t, r = (pre[D] - pre[t]) / (D - t);
        double sc = fabs(l - r) * sqrt(t * (64.0 - t) / 64.0);
        if (sc > best) { best = sc; bt = t; }
    }
    f[n++] = best / s; f[n++] = bt / 64.0;
    double e1[15], e2[15];
    for (int k = 1; k <= 15; k++) {
        double a1 = 0, b1 = 0, a2 = 0, b2 = 0;
        for (int i = 0; i < 32; i++) {
            double c = cos(2.0 * M_PI * k * i / 32.0), sn = sin(2.0 * M_PI * k * i / 32.0);
            a1 += x[i] * c; b1 += x[i] * sn;
            a2 += x[32 + i] * c; b2 += x[32 + i] * sn;
        }
        e1[k - 1] = a1 * a1 + b1 * b1; e2[k - 1] = a2 * a2 + b2 * b2;
    }
    int g1 = 0, g2 = 0;
    for (int k = 1; k < 15; k++) { if (e1[k] > e1[g1]) g1 = k; if (e2[k] > e2[g2]) g2 = k; }
    f[n++] = g1; f[n++] = g2; f[n++] = fabs((double)(g1 - g2)) / 15.0;
    double num = 0, se1 = 0, se2 = 0;
    for (int k = 0; k < 15; k++) { num += sqrt(e1[k] * e2[k]); se1 += e1[k] * e1[k]; se2 += e2[k] * e2[k]; }
    double den = sqrt(se1 * se2) + 1e-9;
    f[n++] = 1.0 - num / den;
    double s1 = 0, s2 = 0, h1 = 0, h2 = 0;
    for (int k = 0; k < 15; k++) {
        double r1 = sqrt(e1[k]), r2 = sqrt(e2[k]);
        s1 += r1; s2 += r2;
        if (k >= 4) { h1 += r1; h2 += r2; }
    }
    f[n++] = h1 / (s1 + 1e-9); f[n++] = h2 / (s2 + 1e-9); f[n++] = h1 / (h1 + h2 + 1e-9);
    double bestp = 0; int bk = 1; double ba = 0, bb = 0;
    for (int k = 1; k <= 15; k++) {
        double a = 0, b = 0;
        for (int i = 0; i < D; i++) {
            double c = cos(2.0 * M_PI * k * i / 64.0), sn = sin(2.0 * M_PI * k * i / 64.0);
            a += x[i] * c; b += x[i] * sn;
        }
        double p = a * a + b * b;
        if (p > bestp) { bestp = p; bk = k; ba = a; bb = b; }
    }
    double vv = 0;
    for (int i = 0; i < D; i++) vv += (x[i] - m) * (x[i] - m);
    f[n++] = bestp / (vv * 32.0 + 1e-9); f[n++] = bk / 15.0;
    double rmax = 0, rs = 0;
    for (int i = 0; i < D; i++) {
        double r = (x[i] - m) - (ba * cos(2.0 * M_PI * bk * i / 64.0) + bb * sin(2.0 * M_PI * bk * i / 64.0)) * (2.0 / 64.0);
        double a = fabs(r); if (a > rmax) rmax = a; rs += r * r;
    }
    f[n++] = rmax / s; f[n++] = sqrt(rs / D) / s;
    double ma3max = 0;
    for (int i = 0; i < D; i++) {
        double a0 = x[i > 0 ? i - 1 : 0], a1 = x[i], a2 = x[i < D - 1 ? i + 1 : D - 1];
        double a = fabs(x[i] - (a0 + a1 + a2) / 3.0);
        if (a > ma3max) ma3max = a;
    }
    f[n++] = ma3max / s;
    double ac = 0;
    for (int i = 0; i < D - 2; i++) ac += d[i] * d[i + 1];
    ac /= (D - 2);
    f[n++] = ac / (vd * vd + 1e-9);
    for (int i = 0; i < n; i++) f[i] = (f[i] - mu[i]) / sd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > NF_MAX || H < 1 || C != 2 ||
        nw != 16 + 4L * ((long)F + F + (long)F * H + H + (long)H * C + C + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    float thr; memcpy(&thr, b2 + C, 4);
    double *dmu = malloc(sizeof(double) * F), *dsd = malloc(sizeof(double) * F);
    for (int i = 0; i < F; i++) { dmu[i] = mu[i]; dsd[i] = sd[i] > 0 ? sd[i] : 1e-9; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    float *h = malloc(sizeof(float) * H);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, dmu, dsd, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += f[j] * W1[(long)j * H + u];
            h[u] = a > 0.0f ? a : 0.0f;
        }
        double s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) {
            s0 += h[u] * W2[(long)u * C + 0];
            s1 += h[u] * W2[(long)u * C + 1];
        }
        unsigned char out = (s1 - s0 > (double)thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```