```hypothesis
Family: label-phys (hand-crafted signal features + deterministic Newton logistic regression).
The three injected anomaly types (spike, level shift, frequency change) are simple dynamical events; a
linear model on raw bytes must learn shifted sinusoid templates, while 7 robust features capture each
mechanism directly: max |2nd diff| and max |1st diff| over a robust noise sigma (spike), half-window
mean difference (shift), log variance ratio (level/variance), signed and |log| zero-crossing-flip ratio
(frequency change), and max residual from a moving median (spike robust to the sinusoid). Features are
standardized; the classifier is trained by full-batch Newton iterations (fully deterministic, no RNG),
stored as a small double vector, and mirrored exactly in infer.c.
Expected: clearly above the ~0.9 majority floor and above label-linear on dev; a result at or below
label-linear would show the features miss the injected mechanisms (most likely the frequency change).
```

```python
"""label-phys: hand-crafted signal features + deterministic Newton logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (no RNG: fully deterministic)
Weights: int32 magic 0x50485953, int32 nf, int32 d; then float64 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

NF = 7
MAGIC = 0x50485953


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    m = d // 2
    d1 = np.diff(X, axis=1)                      # (n, d-1)
    d2 = np.diff(X, 2, axis=1)                   # (n, d-2)
    med = np.median(d1, axis=1, keepdims=True)
    sigma = np.median(np.abs(d1 - med), axis=1) / (1.4826 * math.sqrt(2.0))
    sigma = np.maximum(sigma, 0.5)
    f1 = np.abs(d2).max(axis=1) / (sigma * math.sqrt(6.0))
    f2 = np.abs(d1).max(axis=1) / sigma
    f3 = np.abs(X[:, m:].mean(axis=1) - X[:, :m].mean(axis=1)) / (sigma * math.sqrt(float(d)))
    s1 = np.sign(d1[:, :m - 1]); s2 = np.sign(d1[:, m:])
    fl1 = (s1[:, :-1] * s1[:, 1:] < 0).sum(axis=1)
    fl2 = (s2[:, :-1] * s2[:, 1:] < 0).sum(axis=1)
    f4 = np.log(fl2 + 1.0) - np.log(fl1 + 1.0)
    f5 = np.abs(f4)
    sd1 = np.std(X[:, :m], axis=1); sd2 = np.std(X[:, m:], axis=1)
    f6 = np.log((sd2 + 1e-6) / (sd1 + 1e-6))
    pad = np.pad(X, ((0, 0), (2, 2)), mode="edge")
    sw = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1)
    mm = np.median(sw, axis=2)
    f7 = np.abs(X - mm).max(axis=1) / sigma
    return np.stack([f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n, d = X.shape
    if d % 2 or d < 16:
        raise SystemExit("need even d >= 16")
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd < 1e-9] = 1.0
    Z = np.hstack([(F - mu) / sd, np.ones((n, 1))])
    lam = 1e-4
    w = np.zeros(NF + 1)
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -40, 40)))
        g = Z.T @ (p - y) / n + lam * w
        r = np.clip(p * (1 - p), 1e-6, None)
        H = (Z.T * r) @ Z / n + lam * np.eye(NF + 1)
        w -= np.linalg.solve(H, g)
    out = struct.pack("<3i", MAGIC, NF, d)
    out += np.array(mu, dtype="<f8").tobytes()
    out += np.array(sd, dtype="<f8").tobytes()
    out += np.array(w[:NF], dtype="<f8").tobytes()
    out += np.array([w[NF]], dtype="<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-phys infer: ./infer weights.bin in.rec N
 * Recomputes the 7 signal features per 64-byte window (mirroring train.py exactly) and thresholds
 * a stored linear score. Weights: int32 magic 0x50485953, int32 nf, int32 d; float64 mu[nf], sd[nf],
 * w[nf], b. Output record: one byte, 1 if logit > 0 else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x50485953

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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(double *a, int n) {
    qsort(a, n, sizeof(double), cmp_d);
    return a[(n - 1) / 2];
}

/* median of the 5-sample window around i with edge replication */
static double movmed5(const double *x, int d, int i) {
    double w[5];
    for (int t = 0; t < 5; t++) {
        int j = i + t - 2;
        if (j < 0) j = 0;
        if (j > d - 1) j = d - 1;
        w[t] = x[j];
    }
    return median_of(w, 5);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; memcpy(&magic, wb, 4);
    int32_t nf;    memcpy(&nf, wb + 4, 4);
    int32_t d;     memcpy(&d, wb + 8, 4);
    if (magic != MAGIC || nf != 7 || d < 16 || d % 2) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12 + 8L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12);
    const double *sd = mu + nf;
    const double *w  = sd + nf;
    double bias; memcpy(&bias, w + nf, 8);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int m = d / 2;
    double *X = malloc(sizeof(double) * d);
    double *D1 = malloc(sizeof(double) * (d - 1));
    double *D2 = malloc(sizeof(double) * (d - 2));
    double *tmp = malloc(sizeof(double) * (d - 1));
    double *MM = malloc(sizeof(double) * d);
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) X[j] = (double)xi[j];
        for (int j = 0; j < d - 1; j++) D1[j] = X[j + 1] - X[j];
        for (int j = 0; j < d - 2; j++) D2[j] = X[j + 2] - 2.0 * X[j + 1] + X[j];
        for (int j = 0; j < d - 1; j++) tmp[j] = D1[j];
        double med1 = median_of(tmp, d - 1);
        for (int j = 0; j < d - 1; j++) tmp[j] = fabs(D1[j] - med1);
        double sigma = median_of(tmp, d - 1) / (1.4826 * sqrt(2.0));
        if (sigma < 0.5) sigma = 0.5;
        double f1 = 0.0, f2 = 0.0;
        for (int j = 0; j < d - 2; j++) { double a = fabs(D2[j]); if (a > f1) f1 = a; }
        f1 /= sigma * sqrt(6.0);
        for (int j = 0; j < d - 1; j++) { double a = fabs(D1[j]); if (a > f2) f2 = a; }
        f2 /= sigma;
        double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
        for (int j = 0; j < m; j++) m1 += X[j];
        for (int j = m; j < d; j++) m2 += X[j];
        m1 /= m; m2 /= d - m;
        for (int j = 0; j < m; j++) { double e = X[j] - m1; v1 += e * e; }
        for (int j = m; j < d; j++) { double e = X[j] - m2; v2 += e * e; }
        v1 = sqrt(v1 / m); v2 = sqrt(v2 / (d - m));
        double f3 = fabs(m2 - m1) / (sigma * sqrt((double)d));
        int fl1 = 0, fl2 = 0;
        for (int j = 0; j + 1 < m - 1; j++) if (D1[j] * D1[j + 1] < 0) fl1++;
        for (int j = m; j + 1 < d - 1; j++) if (D1[j] * D1[j + 1] < 0) fl2++;
        double f4 = log((double)fl2 + 1.0) - log((double)fl1 + 1.0);
        double f5 = fabs(f4);
        double f6 = log((v2 + 1e-6) / (v1 + 1e-6));
        for (int j = 0; j < d; j++) MM[j] = movmed5(X, d, j);
        double f7 = 0.0;
        for (int j = 0; j < d; j++) { double a = fabs(X[j] - MM[j]); if (a > f7) f7 = a; }
        f7 /= sigma;
        double F[7] = {f1, f2, f3, f4, f5, f6, f7};
        double s = bias;
        for (int t = 0; t < nf; t++) s += w[t] * ((F[t] - mu[t]) / sd[t]);
        out1 = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```