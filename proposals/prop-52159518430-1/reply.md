```hypothesis
Family: label-polyres — per-window robust polynomial-residual features + logistic head.
Anomaly windows here are synthetic: a spike, a level shift, or a frequency change injected into a
smooth noisy sinusoid. A per-window quadratic least-squares fit absorbs the smooth signal; residuals
then expose each anomaly type with simple statistics (max residual for spikes, residual-mean shift
for level shifts, residual roughness/autocorrelation for frequency changes). Eight handcrafted,
scale-normalized features fed to a logistic regression trained on the labels should beat the raw
byte-table linear model (which must learn the sinusoid shape from scratch through 64 lookups) at a
far lower cost per item (8 features vs 64 table lookups plus feature math). Failure mode: if the
dev accuracy of the logistic head on these features is at or below label-linear, the residuals do
not separate the anomaly types (e.g. quadratic underfits the carrier) and the family is not useful.
Deterministic: fixed seed, pure numpy, single process.
```

```python
"""label-polyres: per-window quadratic-fit residual features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1)
Features (on x = byte/255*8 - 4): fit quadratic to the 64 samples; from residuals r:
max|r|, std(r), mean(r[48:])-mean(r[:16]), max|x-median(x)|, mean|d2(x)|, max|d2(x)|,
lag-1 autocorr of r, mean(r[32:])-mean(r[:32]). Standardize with train means/sds, logistic
(Adam, lr 3e-2, L2 1e-3, batch 64, 300 epochs on 4000 items) on standardized features.
weights.bin: int32 magic 0x504F5231, nfeat, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-2, 1e-3, 64, 300
MAGIC = 0x504F5231


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    t = np.arange(d, dtype=np.float64)
    A = np.stack([np.ones(d), t, t * t], axis=1)          # (d, 3)
    P = A @ np.linalg.solve(A.T @ A, A.T)                  # (d, d) projection
    r = x - x @ P.T                                        # residual from quadratic fit
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    xs = np.sort(x, axis=1)
    med = 0.5 * (xs[:, d // 2 - 1] + xs[:, d // 2]) if d % 2 == 0 else xs[:, d // 2]
    rm = r - r.mean(axis=1, keepdims=True)
    var = (rm ** 2).sum(axis=1)
    ac = (rm[:, :-1] * rm[:, 1:]).sum(axis=1) / np.where(var > 0, var, 1.0)
    return np.stack([
        np.abs(r).max(axis=1),
        r.std(axis=1),
        r[:, -16:].mean(axis=1) - r[:, :16].mean(axis=1),
        np.abs(x - med[:, None]).max(axis=1),
        np.abs(d2).mean(axis=1),
        np.abs(d2).max(axis=1),
        ac,
        r[:, d // 2:].mean(axis=1) - r[:, :d // 2].mean(axis=1),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, nf = Z.shape
    W = np.zeros((nf, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C, dtype=np.float32)[y]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], Y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            g = (P - yy) / len(idx)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-polyres: ./infer weights.bin in.rec N
 * weights.bin: int32 magic 0x504F5231, nfeat, C; float32 mu[nf], sd[nf], W[nf][C], b[C].
 * Per record (d bytes): decode x = b/255*8 - 4, compute the same 8 residual features as train.py
 * (quadratic least-squares fit in double), standardize, logistic argmax (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define NF 8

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

static void features(const unsigned char *xb, int d, double *F) {
    double x[MAXD], r[MAXD], xs[MAXD], d2[MAXD - 2 >= 1 ? MAXD - 2 : 1];
    if (d < 4 || d > MAXD) { fprintf(stderr, "bad record length %d\n", d); exit(3); }
    for (int i = 0; i < d; i++) x[i] = xb[i] / 255.0 * 8.0 - 4.0;
    /* quadratic least squares: solve normal equations for [1, t, t^2] */
    double S[5] = {0, 0, 0, 0, 0}, B[3] = {0, 0, 0};
    for (int i = 0; i < d; i++) {
        double t = i, p = 1.0;
        for (int e = 0; e < 5; e++) { S[e] += p; p *= t; }
        B[0] += x[i]; B[1] += t * x[i]; B[2] += t * t * x[i];
    }
    double M[3][3] = {{S[0], S[1], S[2]}, {S[1], S[2], S[3]}, {S[2], S[3], S[4]}};
    double c[3];
    for (int col = 0; col < 3; col++) {           /* Cramer via cofactors (3x3) */
        double a[2][2]; int ai = 0;
        for (int i = 0; i < 3; i++) {
            if (i == col) continue;
            int aj = 0;
            for (int j = 0; j < 3; j++) { if (j == col) continue; a[ai][aj++] = M[i][j]; }
            ai++;
        }
        c[col] = (B[0] * (a[0][0] * a[1][1] - a[0][1] * a[1][0])
                - B[1] * 0 + 0) /* placeholder, replaced below */;
        (void)a;
    }
    /* solve M c = B by Gaussian elimination */
    double A2[3][4];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) A2[i][j] = M[i][j];
        A2[i][3] = B[i];
    }
    for (int i = 0; i < 3; i++) {
        int piv = i;
        for (int k2 = i + 1; k2 < 3; k2++) if (fabs(A2[k2][i]) > fabs(A2[piv][i])) piv = k2;
        for (int j = 0; j < 4; j++) { double tmp = A2[i][j]; A2[i][j] = A2[piv][j]; A2[piv][j] = tmp; }
        for (int k2 = i + 1; k2 < 3; k2++) {
            double fct = A2[k2][i] / A2[i][i];
            for (int j = i; j < 4; j++) A2[k2][j] -= fct * A2[i][j];
        }
    }
    for (int i = 2; i >= 0; i--) {
        double s = A2[i][3];
        for (int j = i + 1; j < 3; j++) s -= A2[i][j] * c[j];
        c[i] = s / A2[i][i];
    }
    /* residuals and features */
    for (int i = 0; i < d; i++) {
        double t = i;
        r[i] = x[i] - (c[0] + c[1] * t + c[2] * t * t);
        xs[i] = x[i];
    }
    qsort(xs, d, sizeof(double), cmpd);
    double med = (d % 2 == 0) ? 0.5 * (xs[d / 2 - 1] + xs[d / 2]) : xs[d / 2];
    int nd2 = d - 2;
    for (int i = 0; i < nd2; i++) d2[i] = x[i + 2] - 2 * x[i + 1] + x[i];
    double rmean = 0;
    for (int i = 0; i < d; i++) rmean += r[i];
    rmean /= d;
    double vsum = 0, ac = 0, mxr = 0, s1 = 0, s2 = 0, md2 = 0, xMd = 0;
    for (int i = 0; i < d; i++) { double e = r[i] - rmean; vsum += e * e; if (fabs(r[i]) > mxr) mxr = fabs(r[i]); }
    for (int i = 0; i < d - 1; i++) ac += (r[i] - rmean) * (r[i + 1] - rmean);
    for (int i = 0; i < 16; i++) { s1 += r[i]; s2 += r[d - 16 + i]; }
    for (int i = 0; i < nd2; i++) { md2 += fabs(d2[i]); if (fabs(d2[i]) > F[5]) F[5] = fabs(d2[i]); }
    md2 /= nd2;
    for (int i = 0; i < d; i++) if (fabs(x[i] - med) > xMd) xMd = fabs(x[i] - med);
    double h1 = 0, h2 = 0;
    for (int i = 0; i < d / 2; i++) { h1 += r[i]; h2 += r[d / 2 + i]; }
    F[0] = mxr;
    F[1] = sqrt(vsum / d);
    F[2] = s2 / 16.0 - s1 / 16.0;
    F[3] = xMd;
    F[4] = md2;
    F[6] = vsum > 0 ? ac / vsum : 0.0;
    F[7] = h2 / (d - d / 2) - h1 / (d / 2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x504F5231) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != NF || C < 1 || C > 256 || nw != 12L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    float s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        features(xi, (int)k, F);
        double z[NF];
        for (int j = 0; j < nf; j++) {
            double v = sd[j] != 0.0f ? (F[j] - mu[j]) / sd[j] : 0.0;
            z[j] = v;
        }
        unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int j = 0; j < nf; j++) sc += z[j] * W[(long)j * C + c];
            s[c] = (float)sc;
            if (c > 0 && s[c] > s[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```