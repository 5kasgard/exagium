```hypothesis
Family: feat-anova — deterministic residual-feature logistic model ("fit-and-flag"). Each window is projected onto a fixed trigonometric basis (constant, trend, cos/sin for 1..6 cycles over 64 samples); the least-squares residual stream is summarized by 9 scalars: residual std/max/mean, residual-energy ratio, max|Δx|, std(Δx), max|Δ²x|, second-half minus first-half mean, and residual zero-crossing rate. Spikes blow up max|Δx|/max|Δ²x|, level shifts blow up the half-mean difference, frequency changes blow up the residual-energy ratio and zero-crossing rate. A z-scored L2-regularized logistic head over these features should beat label-linear (which must learn the trig basis implicitly) at far lower inference cost (~15k instr/item vs 494k for feat-mlp). Trained with full-batch Adam (no RNG), so byte-identical reruns are trivial. It fails if the injected anomalies are not separable in these statistics (dev accuracy ≤ label-linear's ~0.965).
```

```python
"""feat-anova: fit-and-flag residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x41464531, d, nf; float32 mu[nf], sd[nf], W[nf], b."""
import json, struct, sys
import numpy as np

NF_BASIS = 6  # cos/sin harmonics 1..6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    d = X.shape[1]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    t = np.arange(d, dtype=np.float64)
    cols = [np.ones(d), t]
    for k in range(1, NF_BASIS + 1):
        cols.append(np.cos(2.0 * np.pi * k * t / d))
        cols.append(np.sin(2.0 * np.pi * k * t / d))
    A = np.stack(cols, axis=1)                      # (d, nb)
    nb = A.shape[1]
    G = A.T @ A + 1e-6 * np.eye(nb)
    Ginv = np.linalg.inv(G)                         # symmetric
    beta = (x @ A) @ Ginv                           # (n, nb)
    r = x - beta @ A.T
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    xm = x.mean(axis=1, keepdims=True)
    sse = (r * r).sum(axis=1)
    sst = np.maximum(((x - xm) ** 2).sum(axis=1), 1e-9)
    zc = (np.diff(np.signbit(r), axis=1) != 0).sum(axis=1) / (d - 1.0)
    return np.stack([
        r.std(axis=1),
        np.abs(r).max(axis=1),
        np.abs(r).mean(axis=1),
        sse / sst,
        np.abs(d1).max(axis=1),
        d1.std(axis=1),
        np.abs(d2).max(axis=1),
        x[:, d // 2:].mean(axis=1) - x[:, : d // 2].mean(axis=1),
        zc,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    # full-batch Adam logistic regression, deterministic
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = 0.0; vb = 0.0
    lr, b1, b2, eps, l2 = 0.05, 0.9, 0.999, 1e-8, 1e-4
    for t in range(1, 3001):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        e = p - y
        gw = Z.T @ e / n + l2 * w
        gb = e.mean()
        mw = b1 * mw + (1 - b1) * gw; vw = b2 * vw + (1 - b2) * gw * gw
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb
        w -= lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    out = struct.pack("<4i", 0x41464531, d, nf, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-anova infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x41464531, d, nf, unused; float32 mu[nf], sd[nf], W[nf], b.
 * Output: one byte per record, 1 if logistic score > 0 else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXNB 13
#define NF 9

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

/* solve G (nb x nb) beta = rhs by Gauss elimination with partial pivoting */
static void solve(double G[MAXNB][MAXNB], double *rhs, int nb) {
    for (int c = 0; c < nb; c++) {
        int piv = c;
        for (int i = c + 1; i < nb; i++) if (fabs(G[i][c]) > fabs(G[piv][c])) piv = i;
        if (piv != c) {
            for (int j = 0; j < nb; j++) { double t = G[c][j]; G[c][j] = G[piv][j]; G[piv][j] = t; }
            double t = rhs[c]; rhs[c] = rhs[piv]; rhs[piv] = t;
        }
        double d = G[c][c];
        if (fabs(d) < 1e-30) d = d < 0 ? -1e-30 : 1e-30;
        for (int i = c + 1; i < nb; i++) {
            double f = G[i][c] / d;
            for (int j = c; j < nb; j++) G[i][j] -= f * G[c][j];
            rhs[i] -= f * rhs[c];
        }
    }
    for (int i = nb - 1; i >= 0; i--) {
        double s = rhs[i];
        for (int j = i + 1; j < nb; j++) s -= G[i][j] * rhs[j];
        rhs[i] = s / G[i][i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, nf, unused;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4); memcpy(&unused, wb + 12, 4);
    if (d < 2 || nf != NF || nw != 16 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf, *W = sd + nf;
    float b; memcpy(&b, W + nf, 4);

    int nb = 2 * 6 + 2;
    if (nb > MAXNB) return 3;
    double A[MAXNB][64], *x = malloc(sizeof(double) * d), *r = malloc(sizeof(double) * d);
    double *d1 = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *d2 = malloc(sizeof(double) * (d > 2 ? d - 2 : 1));
    for (int i = 0; i < d; i++) {
        double t = (double)i;
        A[0][i] = 1.0; A[1][i] = t;
        for (int k = 1; k <= 6; k++) {
            double a = 2.0 * M_PI * k * t / (double)d;
            A[1 + 2 * k][i] = cos(a); A[2 + 2 * k][i] = sin(a);
        }
    }
    unsigned char *inp = N ? slurp(argv[2], &nx) : NULL;
    double G[MAXNB][MAXNB], rhs[MAXNB], f[NF];
    for (long it = 0; it < N; it++) {
        uint32_t k; const unsigned char *xi = next_rec(inp, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", it, k, d); return 3; }
        for (int i = 0; i < d; i++) x[i] = (double)xi[i] * (8.0 / 255.0) - 4.0;
        for (int i = 0; i < nb; i++) {
            double s = 0.0;
            for (int j = 0; j < d; j++) s += A[i][j] * x[j];
            rhs[i] = s;
            for (int j = i; j < nb; j++) {
                double s2 = 0.0;
                for (int t = 0; t < d; t++) s2 += A[i][t] * A[j][t];
                G[i][j] = s2; G[j][i] = s2;
            }
            G[i][i] += 1e-6;
        }
        solve(G, rhs, nb);
        for (int i = 0; i < d; i++) {
            double s = 0.0;
            for (int j = 0; j < nb; j++) s += rhs[j] * A[j][i];
            r[i] = x[i] - s;
        }
        for (int i = 0; i < d - 1; i++) d1[i] = x[i + 1] - x[i];
        for (int i = 0; i < d - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
        double m1 = 0.0, m2 = 0.0, ar = 0.0, mr = 0.0, sse = 0.0, xm = 0.0, sst = 0.0;
        for (int i = 0; i < d; i++) { m1 += r[i]; m2 += r[i] * r[i]; ar += fabs(r[i]); xm += x[i]; }
        m1 /= d; m2 /= d; ar /= d; xm /= d;
        for (int i = 0; i < d; i++) { double e = r[i] - m1; if (fabs(r[i]) > mr) mr = fabs(r[i]); sse += r[i] * r[i]; sst += (x[i] - xm) * (x[i] - xm); }
        double v1 = 0.0, md1 = 0.0, md2 = 0.0;
        for (int i = 0; i < d - 1; i++) { v1 += d1[i] * d1[i]; if (fabs(d1[i]) > md1) md1 = fabs(d1[i]); }
        v1 /= (d - 1.0);
        for (int i = 0; i < d - 2; i++) if (fabs(d2[i]) > md2) md2 = fabs(d2[i]);
        double vm1 = 0.0;
        double m1b = 0.0; for (int i = 0; i < d - 1; i++) m1b += d1[i]; m1b /= (d - 1.0);
        for (int i = 0; i < d - 1; i++) vm1 += (d1[i] - m1b) * (d1[i] - m1b);
        vm1 /= (d - 1.0);
        double half = 0.0;
        for (int i = d / 2; i < d; i++) half += x[i];
        for (int i = 0; i < d / 2; i++) half -= x[i];
        half /= d;
        int zc = 0;
        for (int i = 0; i < d - 1; i++) if ((signbit(r[i]) ? 1 : 0) != (signbit(r[i + 1]) ? 1 : 0)) zc++;
        if (sst < 1e-9) sst = 1e-9;
        double sd0 = sqrt(m2 - m1 * m1); if (sd0 < 0) sd0 = 0;
        f[0] = sd0;             f[1] = mr;              f[2] = ar;
        f[3] = sse / sst;       f[4] = md1;             f[5] = sqrt(vm1);
        f[6] = md2;             f[7] = half;            f[8] = (double)zc / (double)(d - 1);
        double s = b;
        for (int i = 0; i < nf; i++) {
            double sdv = sd[i] > 1e-12f ? sd[i] : 1.0f;
            s += W[i] * ((f[i] - mu[i]) / sdv);
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```