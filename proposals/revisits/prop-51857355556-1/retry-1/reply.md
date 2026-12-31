```hypothesis
Family: label-featann — hand-crafted anomaly features + quadratic logistic regression.
The anomalies are injected signals (isolated spike ±8sd, +6sd level shift, frequency change) on smooth
sinusoids, so simple statistics that a per-byte linear table cannot see directly (max first/second difference,
deviation from a moving-average smoother, split-half mean/std/autocorrelation mismatch, autocorrelation drop)
should separate classes almost linearly. I z-score each feature on train stats, add all quadratic terms,
and fit full-batch class-weighted logistic regression with Adam (deterministic, no RNG, seconds of runtime).
Infer.c recomputes the same features in double from the raw bytes and applies the linear/quadratic weights.
Failure mode: if dev accuracy is at or below the label-linear baseline (or below majority floor), the features
are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-featann: hand-crafted anomaly features + quadratic logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
19 base statistics per 64-byte window (decoded x = b/255*8-4): mean, std, max|x-median|, mean/max|d1|,
std d1, max|d2|, split-half mean gap, split-half std gap, max/mean |x - MA5|, count(|x-mu|>2.5sd),
autocorr lags 1..4, |lag1 first half - lag1 second half|, min, max. Standardized, all quadratic terms added,
class-weighted full-batch logistic with Adam.
Weights: int32 magic 0x46454C31, nfeat (base+quad), C, 0; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

NF_BASE = 19
MAGIC = 0x46454C31
LR, L2, STEPS = 0.05, 1e-4, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    n, d = Xb.shape
    x = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    mu = x.mean(1)
    sd = np.sqrt(((x - mu[:, None]) ** 2).sum(1) / d)
    xc = x - mu[:, None]
    med = np.median(x, 1)
    d1 = np.diff(x, 1, 1)
    d2 = np.diff(x, 2, 1)
    cs = np.cumsum(x, 1)
    prev = np.concatenate([np.zeros((n, 1)), cs[:, :-5]], 1)
    resid = x[:, 4:] - (cs[:, 4:] - prev) / 5.0
    cnt = (np.abs(xc) > 2.5 * np.maximum(sd, 1e-12)[:, None]).sum(1).astype(np.float64)
    ss = np.maximum(((xc * xc).sum(1)), 1e-12)
    r = [ (xc[:, L:] * xc[:, :-L]).sum(1) / ss for L in (1, 2, 3, 4) ]
    h1, h2 = x[:, :32], x[:, 32:]
    def lag1(h):
        m = h.mean(1); z = h - m[:, None]
        return (z[:, 1:] * z[:, :-1]).sum(1) / np.maximum((z * z).sum(1), 1e-12)
    F = np.column_stack([
        mu, sd, np.abs(x - med[:, None]).max(1),
        np.abs(d1).mean(1), np.abs(d1).max(1), np.sqrt((d1 ** 2).mean(1)),
        np.abs(d2).max(1),
        np.abs(h2.mean(1) - h1.mean(1)),
        h2.std(1) - h1.std(1),
        np.abs(resid).max(1), np.abs(resid).mean(1),
        cnt, r[0], r[1], r[2], r[3],
        np.abs(lag1(h1) - lag1(h2)),
        x.min(1), x.max(1),
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    B = features(X)
    mu, sd = B.mean(0), B.std(0)
    sd = np.maximum(sd, 1e-12)
    Z = (B - mu) / sd
    nf = NF_BASE
    Q = np.column_stack([Z] + [Z[:, i] * Z[:, j] for i in range(NF_BASE) for j in range(i, NF_BASE)])
    n, k = Q.shape
    cw = np.array([n / (C * max((y == c).sum(), 1)) for c in range(C)])
    W = np.zeros((k, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    sw = cw[y]
    for t in range(1, STEPS + 1):
        S = Q @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None] / n
        gW = Q.T @ G + L2 * W; gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, k, C, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featann: ./infer weights.bin in.rec N — recomputes the 19 anomaly features in double,
 * adds quadratic terms (i<=j, same order as train.py), standardized, argmax over C classes.
 * Weights: magic 0x46454C31, int32 nfeat, C, 0; double mu[nf], sd[nf]; float W[nf][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF_BASE 19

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double lag1(const double *h) {
    double m = 0; for (int i = 0; i < 32; i++) m += h[i]; m /= 32.0;
    double num = 0, den = 0;
    for (int i = 0; i < 32; i++) { double z = h[i] - m; den += z * z; if (i) num += z * h[i - 1] - m * (h[i] + h[i - 1]) + m * m; }
    /* recompute cleanly: */
    num = 0;
    for (int i = 1; i < 32; i++) num += (h[i] - m) * (h[i - 1] - m);
    return den > 1e-12 ? num / den : 0.0;
}

static void feats(const unsigned char *xb, double *F) {
    double x[64], mu = 0, ss = 0, med;
    for (int i = 0; i < 64; i++) { x[i] = xb[i] / 255.0 * 8.0 - 4.0; mu += x[i]; }
    mu /= 64.0;
    for (int i = 0; i < 64; i++) ss += (x[i] - mu) * (x[i] - mu);
    double sd = sqrt(ss / 64.0);
    double sorted[64]; memcpy(sorted, x, sizeof x); qsort(sorted, 64, sizeof(double), cmpd);
    med = 0.5 * (sorted[31] + sorted[32]);
    double madm = 0; for (int i = 0; i < 64; i++) { double a = fabs(x[i] - med); if (a > madm) madm = a; }
    double d1[63], d2[62];
    for (int i = 0; i < 63; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];
    double ad1m = 0, ad1s = 0, ad2m = 0, sd1 = 0;
    for (int i = 0; i < 63; i++) { double a = fabs(d1[i]); ad1s += a; if (a > ad1m) ad1m = a; sd1 += d1[i] * d1[i]; }
    for (int i = 0; i < 62; i++) { double a = fabs(d2[i]); if (a > ad2m) ad2m = a; }
    double cs = 0, rmax = 0, rabs = 0;
    for (int i = 4; i < 64; i++) {
        cs += x[i]; double prev = (i >= 5) ? 0 : 0; (void)prev;
    }
    /* moving average MA5 ending at i (i=4..63): */
    double run = x[0] + x[1] + x[2] + x[3];
    rmax = rabs = 0;
    for (int i = 4; i < 64; i++) {
        run += x[i];
        double r = x[i] - run / 5.0;
        double a = fabs(r); rabs += a; if (a > rmax) rmax = a;
        run -= x[i - 4];
    }
    rabs /= 60.0;
    int cnt = 0; double lim = 2.5 * (sd > 1e-12 ? sd : 1e-12);
    for (int i = 0; i < 64; i++) if (fabs(x[i] - mu) > lim) cnt++;
    double num[5] = {0, 0, 0, 0, 0};
    for (int L = 1; L <= 4; L++)
        for (int i = L; i < 64; i++) num[L] += (x[i] - mu) * (x[i - L] - mu);
    double rL[5]; for (int L = 1; L <= 4; L++) rL[L] = ss > 1e-12 ? num[L] / ss : 0.0;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[i + 32]; }
    m1 /= 32.0; m2 /= 32.0;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < 32; i++) { s1 += (x[i] - m1) * (x[i] - m1); s2 += (x[i + 32] - m2) * (x[i + 32] - m2); }
    double sd1h = sqrt(s1 / 32.0), sd2h = sqrt(s2 / 32.0);
    double ra = lag1(x), rb = lag1(x + 32);
    double mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double v[NF_BASE] = { mu, sd, madm, ad1s / 63.0, ad1m, sqrt(sd1 / 63.0), ad2m,
                          fabs(m2 - m1), sd2h - sd1h, rmax, rabs, (double)cnt,
                          rL[1], rL[2], rL[3], rL[4], fabs(ra - rb), mn, mx };
    for (int i = 0; i < NF_BASE; i++) F[i] = v[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "FEL1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, C, spare;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&spare, wb + 12, 4);
    if (C < 1 || C > 256 || nf < NF_BASE || spare != 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 8L * 2 * nf + 4L * nf * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + nf;
    const float *W = (const float *)(sd + nf);
    const float *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF_BASE], Z[1000];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, F);
        int kk = 0;
        for (int a = 0; a < NF_BASE; a++) {
            Z[kk++] = (F[a] - mu[a]) / sd[a];
        }
        for (int a = 0; a < NF_BASE; a++)
            for (int c = a; c < NF_BASE; c++)
                Z[kk++] = Z[a] * Z[c];
        if (kk != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        int best = 0; float bs = b[0];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < nf; f++) s += (float)Z[f] * W[(long)f * C + c];
            if (c == 0 || s > bs) { bs = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        if (fwrite(&out, 1, 1, stdout) != 1) return 3;
    }
    return 0;
}
```