```hypothesis
Family: label-residfeat — a handcrafted "anomaly-geometry" feature extractor + logistic head, trained in numpy, evaluated in C.
Each 64-sample window is least-squares fit with a quadratic trend; the model uses residual and split-window
statistics: max/abs residual, residual rms, first-half vs second-half mean and variance, slope change
(first-16 vs last-16), zero crossings, lag-1 residual autocorrelation, and max consecutive residual jump.
These directly separate the three injected anomaly types (spike -> max residual/jump, level shift -> split
mean + variance ratio, frequency change -> zero crossings + slope change + autocorrelation), which a
per-byte table model must learn pixel-by-pixel with 10% positive rate. All features are closed-form, so
training is seconds and inference is O(64) double math per item — far cheaper per item than the table dot
product. Failure mode: if the dev accuracy does not exceed label-linear (or cost does not drop at equal
accuracy), the injected anomalies are not captured by these statistics and the family is dead.
```

```python
"""label-residfeat: quadratic-fit residual + split-window features -> logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x52465331, nf, C; float32 mu[nf], sd[nf], W[C][nf], b[C]."""
import json, struct, sys
import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n,64) uint8 -> (n,nf) float64
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    # quadratic fit by normal equations, solved once (t fixed)
    A = np.stack([np.ones(d), t, t * t], axis=1)
    G = A.T @ A
    Ginv = np.linalg.inv(G)
    coef = X.astype(np.float64) @ (A @ Ginv)          # (n,3)
    fit = coef @ A.T
    r = X.astype(np.float64) - fit
    half = d // 2
    m1 = r[:, :half].mean(1); m2 = r[:, half:].mean(1)
    v1 = r[:, :half].var(1); v2 = r[:, half:].var(1)
    t1 = t[:16]; t2 = t[-16:]
    s1 = ((X[:, :16] - X[:, :16].mean(1, keepdims=True)) * (t1 - t1.mean())).sum(1)
    s2 = ((X[:, -16:] - X[:, -16:].mean(1, keepdims=True)) * (t2 - t2.mean())).sum(1)
    xc = X.astype(np.float64) - X.mean(1, keepdims=True)
    zc = ((xc[:, 1:] * xc[:, :-1]) < 0).sum(1).astype(np.float64)
    rr = r - r.mean(1, keepdims=True)
    denom = (rr * rr).sum(1) + 1e-9
    lag1 = (rr[:, 1:] * rr[:, :-1]).sum(1) / denom
    jump = np.abs(np.diff(r, axis=1)).max(1)
    F = np.stack([
        X.mean(1), X.std(1),
        np.abs(r).max(1), np.sqrt((r * r).mean(1)),
        m1 - m2, np.log((v2 + 1.0) / (v1 + 1.0)),
        (s2 - s1) / 1e3, zc,
        lag1, jump,
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0); sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, F.shape[1])); b = np.zeros(C)
    for _ in range(ITERS):
        S = Z @ W.T + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        gP = (P - Y) / n
        gW = gP.T @ Z + L2 * W
        gb = gP.sum(0)
        W -= LR * gW; b -= LR * gb
    hdr = struct.pack("<4i", 0x52465331, F.shape[1], C, 0)
    out = hdr + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() \
        + W.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-residfeat: ./infer weights.bin in.rec N
 * Quadratic-fit residual + split-window features -> standardized -> linear argmax over classes.
 * Weights: int32 magic 0x52465331, nf, C, 0; float32 mu[nf], sd[nf], W[C][nf], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 10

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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double mean(const double *v, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += v[i]; return s / (b - a);
}
static double varr(const double *v, int a, int b) {
    double m = mean(v, a, b), s = 0;
    for (int i = a; i < b; i++) { double d = v[i] - m; s += d * d; }
    return s / (b - a);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52465331) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != NF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)C * nf + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)C * nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* quadratic fit for t = 0..63: normal equations solved in closed form here */
    double t[D], A[3][D];
    for (int i = 0; i < D; i++) { t[i] = i; A[0][i] = 1.0; A[1][i] = i; A[2][i] = (double)i * i; }
    double G[3][3], Gi[3][3];
    for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) {
        double s = 0; for (int i = 0; i < D; i++) s += A[p][i] * A[q][i]; G[p][q] = s;
    }
    double det = G[0][0]*(G[1][1]*G[2][2]-G[1][2]*G[2][1])
               - G[0][1]*(G[1][0]*G[2][2]-G[1][2]*G[2][0])
               + G[0][2]*(G[1][0]*G[2][1]-G[1][1]*G[2][0]);
    double id = 1.0 / det;
    Gi[0][0] =  (G[1][1]*G[2][2]-G[1][2]*G[2][1]) * id;
    Gi[0][1] = -(G[0][1]*G[2][2]-G[0][2]*G[2][1]) * id;
    Gi[0][2] =  (G[0][1]*G[1][2]-G[0][2]*G[1][1]) * id;
    Gi[1][0] = -(G[1][0]*G[2][2]-G[1][2]*G[2][0]) * id;
    Gi[1][1] =  (G[0][0]*G[2][2]-G[0][2]*G[2][0]) * id;
    Gi[1][2] = -(G[0][0]*G[1][2]-G[0][2]*G[1][0]) * id;
    Gi[2][0] =  (G[1][0]*G[2][1]-G[1][1]*G[2][0]) * id;
    Gi[2][1] = -(G[0][0]*G[2][1]-G[0][1]*G[2][0]) * id;
    Gi[2][2] =  (G[0][0]*G[1][1]-G[0][1]*G[1][0]) * id;
    /* P = A @ Gi : project bytes onto quadratic basis inverse */
    double P[3][D];
    for (int p = 0; p < 3; p++) for (int i = 0; i < D; i++) {
        double s = 0;
        for (int q = 0; q < 3; q++) s += A[q][i] * Gi[q][p];
        P[p][i] = s;
    }

    double xf[D], fit[D], r[D], F[NF];
    float sc[256];
    for (long it = 0; it < N; it++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", it, k, D); return 3; }
        double m = 0; for (int i = 0; i < D; i++) { xf[i] = xi[i]; m += xf[i]; } m /= D;
        double v = 0; for (int i = 0; i < D; i++) { double d2 = xf[i]-m; v += d2*d2; } v /= D;
        for (int p = 0; p < 3; p++) {
            double c = 0; for (int i = 0; i < D; i++) c += P[p][i] * xf[i];
            for (int i = 0; i < D; i++) fit[i] += c * A[p][i];
        }
        for (int i = 0; i < D; i++) fit[i] = 0;
        double coef[3];
        for (int p = 0; p < 3; p++) { coef[p] = 0; for (int i = 0; i < D; i++) coef[p] += P[p][i] * xf[i]; }
        for (int i = 0; i < D; i++) fit[i] = coef[0]*A[0][i] + coef[1]*A[1][i] + coef[2]*A[2][i];
        for (int i = 0; i < D; i++) r[i] = xf[i] - fit[i];
        double arm = 0, rm = 0, rms = 0, jump = 0;
        for (int i = 0; i < D; i++) { arm += fabs(r[i]); rm += r[i]; rms += r[i]*r[i]; }
        arm /= D; rm /= D; rms /= D;
        double mx = fabs(r[0]);
        for (int i = 1; i < D; i++) if (fabs(r[i]) > mx) mx = fabs(r[i]);
        for (int i = 1; i < D; i++) { double j = fabs(r[i]-r[i-1]); if (j > jump) jump = j; }
        double m1 = mean(r, 0, 32), m2 = mean(r, 32, 64);
        double v1 = varr(r, 0, 32), v2 = varr(r, 32, 64);
        double s1 = 0, s2 = 0;
        { double tm = 7.5; for (int i = 0; i < 16; i++) s1 += (xf[i] - mean(xf,0,16)) * (i - tm); }
        { double tm = 55.5; for (int i = 48; i < 64; i++) s2 += (xf[i] - mean(xf,48,64)) * (i - tm); }
        double zc = 0;
        for (int i = 1; i < D; i++) if ((xf[i]-m)*(xf[i-1]-m) < 0) zc += 1;
        double rmean = rm, lag1n = 0, lag1d = 1e-9;
        for (int i = 0; i < D; i++) { double d2 = r[i]-rmean; lag1d += d2*d2; }
        for (int i = 1; i < D; i++) lag1n += (r[i]-rmean)*(r[i-1]-rmean);
        F[0]=m; F[1]=sqrt(v); F[2]=mx; F[3]=sqrt(rms); F[4]=m1-m2;
        F[5]=log((v2+1.0)/(v1+1.0)); F[6]=(s2-s1)/1e3; F[7]=zc; F[8]=lag1n/lag1d; F[9]=jump;
        double best = 0; int bc = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += (double)W[(long)c*NF+j] * ((F[j]-(double)mu[j])/(double)sd[j]);
            sc[c] = (float)s;
            if (c == 0 || s > best) { best = s; bc = c; }
        }
        (void)sc;
        unsigned char out = (unsigned char)bc;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```