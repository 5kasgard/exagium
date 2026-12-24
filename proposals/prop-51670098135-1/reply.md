```hypothesis
Family: label-resid — "detrend + residual features + logistic regression" for fixed-length ordinal windows.
Idea: normal windows are smooth sinusoids; all three injected anomaly types (spike, level shift,
frequency change) are exactly what a robust global trend fit exposes. Per window, decode bytes to
values, fit a quadratic in time by least squares, and use as features (a) fit residuals (spike, level
shift), (b) first differences (spike edges), (c) raw z-scored values (frequency change shape). A
linear model on these ~191 features should separate the 10% anomalous windows far better than the
per-byte table model in label-linear, which cannot see cross-position structure at all.
Determinism: zeros init, full-batch Adam, no RNG. Cost: one 3x3 solve + O(d) features per item in C,
comparable to label-linear's 64 table lookups.
Falsification: if dev accuracy of label-resid <= label-linear (or the majority floor of ~0.895),
the trend/residual features are not capturing the injected anomaly types and the family should be
dropped.
```

```python
"""label-resid: quadratic-detrend residual features + logistic regression for fixed-size ordinal byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: zeros init, full-batch Adam, no RNG)
Features per window of d bytes: value v = x/255*8-4; quadratic LS fit over time; residuals r (d),
first differences dv (d-1), raw values (d). Standardized with training mean/sd. Weights format:
int32 magic 0x52455331, d, k, C; float32 mu[k], sd[k], W[k*C], b[C]."""
import json, struct, sys

import numpy as np

STEPS, LR, L2 = 4000, 0.3, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    d = X.shape[1]
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    t = (np.arange(d, dtype=np.float64) / (d - 1.0)) * 2.0 - 1.0
    A = np.stack([np.ones(d), t, 2.0 * t * t - 1.0], axis=1)      # (d,3)
    G = A.T @ A
    coef = np.linalg.solve(G, v @ A)                              # (n,3)
    r = v - (coef @ A.T)
    dv = np.diff(v, axis=1)
    return np.concatenate([r, dv, v], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, k = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    W = np.zeros((k, C), np.float64)
    b = np.zeros(C, np.float64)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for step in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        gP = (P - Y) / n
        gW = Z.T @ gP + L2 * W
        gb = gP.sum(0)
        for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** step)) / (np.sqrt(vv / (1 - 0.999 ** step)) + 1e-8)
    out = struct.pack("<4i", 0x52455331, X.shape[1], k, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes quadratic-detrend residual features per window and applies the stored linear model.
 * Weights: int32 magic 0x52455331, d, k, C; f32 mu[k], sd[k], W[k*C], b[C]. Output: one byte class per record. */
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

/* solve 3x3 symmetric system M c = B via Cramer; returns 0 if singular */
static int solve3(const double M[3][3], const double B[3], double c[3]) {
    double det = M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1])
               - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0])
               + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]);
    if (det == 0.0) return 0;
    double id = 1.0 / det;
    c[0] = id*(B[0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1])
             - M[0][1]*(B[1]*M[2][2]-M[1][2]*B[2])
             + M[0][2]*(B[1]*M[2][1]-M[1][1]*B[2]));
    c[1] = id*(M[0][0]*(B[1]*M[2][2]-M[1][2]*B[2])
             - B[0]*(M[1][0]*M[2][2]-M[1][2]*M[2][0])
             + M[0][2]*(M[1][0]*B[2]-B[1]*M[2][0]));
    c[2] = id*(M[0][0]*(M[1][1]*B[2]-B[1]*M[2][1])
             - M[0][1]*(M[1][0]*B[2]-B[1]*M[2][0])
             + B[0]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]));
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52455331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d < 2 || k != 3 * d - 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * k + (long)k * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + k;
    const float *W = sd + k, *b = W + (long)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * k);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = xi[j] / 255.0 * 8.0 - 4.0;
        /* quadratic LS fit over t = 2j/(d-1) - 1 with basis {1, t, 2t^2-1} */
        double M[3][3] = {{0}}, B[3] = {0}, t1 = 0.0, t2 = 0.0, t4 = 0.0;
        for (int j = 0; j < d; j++) {
            double t = 2.0 * j / (double)(d - 1) - 1.0;
            double u = 2.0 * t * t - 1.0;
            t1 += t; t2 += t * t; t4 += u * u;
            B[0] += v[j]; B[1] += t * v[j]; B[2] += u * v[j];
        }
        M[0][0] = d; M[0][1] = t1; M[0][2] = t2;   /* odd moments vanish by symmetry */
        M[1][1] = t2; M[1][2] = t1; M[2][2] = t4;
        M[2][0] = t2; M[2][1] = t1; M[1][0] = t1;
        double c[3] = {0, 0, 0};
        solve3(M, B, c);
        int off = 0;
        for (int j = 0; j < d; j++) {
            double t = 2.0 * j / (double)(d - 1) - 1.0;
            f[off++] = v[j] - (c[0] + c[1] * t + c[2] * (2.0 * t * t - 1.0));
        }
        for (int j = 0; j + 1 < d; j++) f[off++] = v[j + 1] - v[j];
        for (int j = 0; j < d; j++) f[off++] = v[j];
        for (int w = 0; w < C; w++) sc[w] = b[w];
        for (int j = 0; j < k; j++) {
            double s = (f[j] - mu[j]) / (sd[j] < 1e-6f ? 1e-6 : (double)sd[j]);
            for (int w = 0; w < C; w++) sc[w] += s * W[(long)j * C + w];
        }
        unsigned char best = 0;
        for (int w = 1; w < C; w++) if (sc[w] > sc[best]) best = (unsigned char)w;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```