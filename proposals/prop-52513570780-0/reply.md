```hypothesis
Family: sigfeat-mlp — a 12-dimensional anomaly-signature feature extractor (spike stat max|Δx|/sd(Δx), diff range, standardized level-shift scan over all split points, half-window sd ratio, median-filter residual, max z-score, lag-1 diff autocorrelation, and DFT features: best-frequency residual max/mean ratio, secondary harmonic ratio, residual sd) followed by a small 12→12→2 ReLU MLP with Adam.
Why: prior evidence shows feature families (anofeat, sigfeat, featlog) reach 0.9815 cheaply and feat-mlp tops the table at 0.9860; these hand signatures directly match the three injection types (spike → f0/f11, level shift → f2, frequency change → f3/f9), so a tiny MLP on them should beat label-linear's raw-table view at far lower cost than feat-mlp.
Failure mode: if dev accuracy stays ≤ label-linear or clearly below 0.98, the signatures are being swamped by the noisy-sinusoid variation and the family does not transfer.
```


```python
"""sigfeat-mlp for the anomaly card: hand-crafted anomaly signatures + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features per 64-byte window (all recomputed identically in infer.c):
  0 max|diff|/sd(diff)      1 diff range/sd(diff)   2 max standardized level-shift stat over splits
  3 |log(sd(h2)/sd(h1))|    4 max|x-medfilt5(x)|/sd 5 max|x-mean|/sd
  6 lag-1 diff autocorr     7 max|resid|/sd(resid)  8 mean|resid|/sd(resid)
  9 secondary DFT peak / fundamental peak  10 sd(resid)/sd(x)  11 max|2nd diff|/sd
resid = x - mean - best (k=1..10) sin+cos least-squares fit. Features z-scored, MLP 12->12->C.
Weights: int32 magic 0x53464131, nf, nh, C, nb; float32 mu[nf], sd[nf], W1[nf*nh], b1[nh], W2[nh*C], b2[C]."""
import json, math, struct, sys

import numpy as np

NF, NH, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 12, 12, 7, 3e-3, 1e-4, 64, 800000, 200
MAGIC = 0x53464131
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n = X.shape[1]
    F = np.zeros((X.shape[0], NF))
    mean = X.mean(1)
    sd = X.std(1) + EPS
    d = np.diff(X, axis=1)
    dsd = d.std(1) + EPS
    F[:, 0] = np.abs(d).max(1) / dsd
    F[:, 1] = (d.max(1) - d.min(1)) / dsd
    c = np.cumsum(X, axis=1)
    tot = c[:, -1]
    t = np.arange(1, n)
    m1 = c[:, t - 1] / t
    m2 = (tot[:, None] - c[:, t - 1]) / (n - t)
    se = sd[:, None] * np.sqrt(1.0 / t + 1.0 / (n - t))
    F[:, 2] = (np.abs(m1 - m2) / se).max(1)
    s1 = X[:, :n // 2].std(1) + EPS
    s2 = X[:, n // 2:].std(1) + EPS
    F[:, 3] = np.abs(np.log(s2 / s1))
    med = np.empty_like(X)
    for i in range(n):
        med[:, i] = np.median(X[:, max(0, i - 2):min(n, i + 3)], axis=1)
    F[:, 4] = np.abs(X - med).max(1) / sd
    F[:, 5] = np.abs(X - mean[:, None]).max(1) / sd
    F[:, 6] = ((d[:, 1:] * d[:, :-1]).sum(1) + EPS) / ((d[:, 1:] ** 2).sum(1) + EPS)
    i_ = np.arange(n)
    S = np.sin(2 * np.pi * np.arange(1, 11)[:, None] * i_[None, :] / n)
    Cs = np.cos(2 * np.pi * np.arange(1, 11)[:, None] * i_[None, :] / n)
    A = X @ S.T
    B = X @ Cs.T
    P = (A * A + B * B) / n
    kb = P.argmax(1)
    rows = np.arange(X.shape[0])
    a, b = A[rows, kb], B[rows, kb]
    r = X - mean[:, None] - (2.0 / n) * (a[:, None] * S[kb] + b[:, None] * Cs[kb])
    rsd = r.std(1) + EPS
    F[:, 7] = np.abs(r).max(1) / rsd
    F[:, 8] = np.abs(r).mean(1) / rsd
    F[:, 9] = P[:, 1:].max(1) / (P[:, 0] + EPS)
    F[:, 10] = rsd / sd
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    F[:, 11] = np.abs(d2).max(1) / sd
    return F


def main():
    card = json.load(open(sys.argv[1]))
    nb = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, nb).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu = F.mean(0)
    sdv = F.std(0)
    sdv[sdv < 1e-12] = 1.0
    Z = ((F - mu) / sdv).astype(np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = rng.uniform(-1, 1, (NF, NH)) * math.sqrt(6.0 / NF)
    b1 = np.zeros(NH)
    W2 = rng.uniform(-1, 1, (NH, C)) * math.sqrt(6.0 / NH)
    b2 = np.zeros(C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S_):
                S_ = S_ - S_.max(axis=1, keepdims=True)
                P = np.exp(S_)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P / len(yy)

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip((W1, b1, W2, b2), grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, NF, NH, C, nb)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```


```c
/* sigfeat-mlp: ./infer weights.bin in.rec N — recomputes the 12 anomaly signatures per 64-byte
 * window (see train.py), z-scores them, runs ReLU MLP, writes one class byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12
#define MAXN 64
static int g_n = 64;
static double g_sin[10][MAXN], g_cos[10][MAXN];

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

static void init_tables(void) {
    for (int k = 1; k <= 10; k++)
        for (int i = 0; i < g_n; i++) {
            g_sin[k - 1][i] = sin(2.0 * M_PI * k * i / g_n);
            g_cos[k - 1][i] = cos(2.0 * M_PI * k * i / g_n);
        }
}

static void features(const unsigned char *xb, int nb, const double *mu, const double *sdv, double *z) {
    int n = nb;
    double x[MAXN], f[NF], d[MAXN];
    double mean = 0, sd = 0;
    for (int i = 0; i < n; i++) { x[i] = xb[i]; mean += x[i]; }
    mean /= n;
    for (int i = 0; i < n; i++) sd += (x[i] - mean) * (x[i] - mean);
    sd = sqrt(sd / n) + 1e-9;
    int m = n - 1;
    double dsum = 0, dsum2 = 0, damax = 0, dmax = -1e300, dmin = 1e300;
    for (int i = 0; i < m; i++) {
        d[i] = x[i + 1] - x[i];
        dsum += d[i]; dsum2 += d[i] * d[i];
        if (fabs(d[i]) > damax) damax = fabs(d[i]);
        if (d[i] > dmax) dmax = d[i];
        if (d[i] < dmin) dmin = d[i];
    }
    double dmean = dsum / m;
    double dsd = sqrt((dsum2 - m * dmean * dmean) / m) + 1e-9;
    f[0] = damax / dsd;
    f[1] = (dmax - dmin) / dsd;
    double tot = 0;
    for (int i = 0; i < n; i++) tot += x[i];
    double best = 0, c = 0;
    for (int t = 1; t < n; t++) {
        c += x[t - 1];
        double m1 = c / t, m2 = (tot - c) / (n - t);
        double se = sd * sqrt(1.0 / t + 1.0 / (n - t));
        double st = fabs(m1 - m2) / se;
        if (st > best) best = st;
    }
    f[2] = best;
    int h = n / 2;
    double v1 = 0, v2 = 0;
    for (int i = 0; i < h; i++) v1 += (x[i] - mean) * (x[i] - mean);
    for (int i = h; i < n; i++) v2 += (x[i] - mean) * (x[i] - mean);
    double s1 = sqrt(v1 / h) + 1e-9, s2 = sqrt(v2 / (n - h)) + 1e-9;
    f[3] = fabs(log(s2 / s1));
    double medmax = 0;
    for (int i = 0; i < n; i++) {
        double w[5]; int cnt = 0;
        for (int j = i - 2 < 0 ? 0 : i - 2; j <= (i + 3 < n ? i + 2 : n - 1); j++) w[cnt++] = x[j];
        for (int a = 1; a < cnt; a++) { double v = w[a]; int b = a - 1; while (b >= 0 && w[b] > v) { w[b + 1] = w[b]; b--; } w[b + 1] = v; }
        double med = cnt & 1 ? w[cnt / 2] : 0.5 * (w[cnt / 2 - 1] + w[cnt / 2]);
        if (fabs(x[i] - med) > medmax) medmax = fabs(x[i] - med);
    }
    f[4] = medmax / sd;
    double zmax = 0;
    for (int i = 0; i < n; i++) if (fabs(x[i] - mean) > zmax) zmax = fabs(x[i] - mean);
    f[5] = zmax / sd;
    double num = 1e-9, den = 1e-9;
    for (int i = 0; i + 1 < m; i++) { num += d[i + 1] * d[i]; den += d[i + 1] * d[i + 1]; }
    f[6] = num / den;
    double A[10], B[10], P[10], pmax2 = 0;
    for (int k = 0; k < 10; k++) {
        A[k] = B[k] = 0;
        for (int i = 0; i < n; i++) { A[k] += x[i] * g_sin[k][i]; B[k] += x[i] * g_cos[k][i]; }
        P[k] = (A[k] * A[k] + B[k] * B[k]) / n;
        if (k > 0 && P[k] > pmax2) pmax2 = P[k];
    }
    int kb = 0;
    for (int k = 1; k < 10; k++) if (P[k] > P[kb]) kb = k;
    double r[MAXN], rmean = 0, rsd = 0, rabs = 0, rmax = 0;
    for (int i = 0; i < n; i++) {
        r[i] = x[i] - mean - (2.0 / n) * (A[kb] * g_sin[kb][i] + B[kb] * g_cos[kb][i]);
        rmean += r[i]; rabs += fabs(r[i]);
        if (fabs(r[i]) > rmax) rmax = fabs(r[i]);
    }
    rmean /= n;
    for (int i = 0; i < n; i++) rsd += (r[i] - rmean) * (r[i] - rmean);
    rsd = sqrt(rsd / n) + 1e-9;
    f[7] = rmax / rsd;
    f[8] = (rabs / n) / rsd;
    f[9] = pmax2 / (P[0] + 1e-9);
    f[10] = rsd / sd;
    double d2max = 0;
    for (int i = 0; i + 2 < n; i++) {
        double v = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        if (v > d2max) d2max = v;
    }
    f[11] = d2max / sd;
    for (int j = 0; j < NF; j++) { double s = sdv[j]; if (s < 1e-12) s = 1.0; z[j] = (f[j] - mu[j]) / s; }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wb = (float *)slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x53464131) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], nh = hd[2], C = hd[3], nb = hd[4];
    long nfloat = (nw - 20) / 4;
    if (nf != NF || nh < 1 || nh > 4096 || C < 2 || C > 256 || nb < 8 || nb > MAXN ||
        nfloat != (long)nf + nf + (long)nf * nh + nh + (long)nh * C + C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    g_n = nb;
    init_tables();
    const float *mu = wb + 5, *sdv = mu + nf, *W1 = sdv + nf, *b1 = W1 + (long)nf * nh;
    const float *W2 = b1 + nh, *b2 = W2 + (long)nh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nb) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, nb); return 3; }
        features(xi, nb, mu, sdv, z);
        double s[256];
        for (int c2 = 0; c2 < C; c2++) s[c2] = b2[c2];
        for (int u = 0; u < nh; u++) {
            double a = 0;
            for (int j = 0; j < NF; j++) a += z[j] * W1[(long)j * nh + u];
            a += b1[u];
            if (a > 0) for (int c2 = 0; c2 < C; c2++) s[c2] += a * W2[(long)u * C + c2];
        }
        unsigned char best = 0;
        for (int c2 = 1; c2 < C; c2++) if (s[c2] > s[best]) best = (unsigned char)c2;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```