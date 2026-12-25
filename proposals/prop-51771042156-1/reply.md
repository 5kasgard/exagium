```hypothesis
Family: "label-anostat" — a hand-crafted deviation-statistics feature model. Instead of a linear
model over raw (z-scored) bytes, compute per-window anomaly statistics: per-position z-residuals
(using per-position train mean/sd stored in the weights), then max|r|, mean|r|, RMS, half-vs-half
mean shift, exceedance count, residual sign-change rate, lag-1 product, max first difference, and
range. A softmax logistic head over these 9 standardized features is trained in numpy. This should
beat label-linear because the anomalies are signed-symmetric (a spike is +8sd or -8sd, so a purely
linear byte model cannot use |deviation|), while spike/level-shift/frequency-change each map to a
distinct statistic here. Bias offset is tuned only on the tuning split (last 20% of train.in).
Failure signature: dev accuracy at or below label-linear, or the tuned offset ≈ 0 with no gain —
would indicate the linear table already captures the deviations and the statistic bottleneck loses
information.
```

```python
"""label-anostat: deviation-statistics features + softmax logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-free full-batch GD)
Per-position mean/sd and feature mean/sd are stored as float32 and re-rounded in training so that the
C inference (double math) sees exactly the same constants. Weights format: int32 magic 0x31464E41, d, F, C;
float32 mu[d], sd[d], fmu[F], fsd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464E41
ITERS, LR, L2 = 3000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """Per-position normalization stats (float32, as exported) and the F deviation features (float64)."""
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, np.float32(1.0), sd.astype(np.float32))
    r = (X - mu.astype(np.float64)) / sd.astype(np.float64)
    d = X.shape[1]
    h1, h2 = d // 2, d - d // 2
    F = np.stack([
        np.abs(r).max(axis=1),
        np.abs(r).mean(axis=1),
        np.sqrt((r * r).mean(axis=1)),
        np.abs(r[:, h1:].mean(axis=1) - r[:, :h1].mean(axis=1)),
        (np.abs(r) > 3.0).mean(axis=1),
        (r[:, :-1] * r[:, 1:] < 0).mean(axis=1),
        (r[:, :-1] * r[:, 1:]).mean(axis=1),
        np.abs(np.diff(r, axis=1)).max(axis=1),
        r.max(axis=1) - r.min(axis=1),
    ], axis=1)
    return mu, sd, F


def standardize(F):
    fmu = F.mean(axis=0).astype(np.float32)
    fsd = F.std(axis=0)
    fsd = np.where(fsd < 1e-6, np.float32(1.0), fsd.astype(np.float32))
    return fmu, fsd, (F - fmu.astype(np.float64)) / fsd.astype(np.float64)


def fit(Z, y, C):
    n, F = Z.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((C, F))
    b = np.zeros(C)
    for _ in range(ITERS):
        S = Z @ W.T + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        W -= LR * (G.T @ Z + L2 * W)
        b -= LR * G.sum(axis=0)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d, n = card["classes"], X.shape[1], len(y)

    # tuning split: last 20% of train.in, file order
    cut = n - n // 5
    mu, sd, F = feats(X[:cut])
    fmu, fsd, Z = standardize(F)
    W, b = fit(Z, y[:cut], C)
    s1 = Z @ (W[1] - W[0]) + (b[1] - b[0])
    best_k, best_acc = 0, -1.0
    for k in range(-60, 61):
        off = k * 0.05
        acc = ((s1 + off) > 0).astype(np.int64).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k
    off = best_k * 0.05

    # final fit on all of train, with tuned class-1 bias offset
    mu, sd, F = feats(X)
    fmu, fsd, Z = standardize(F)
    W, b = fit(Z, y, C)
    b[1] += off

    out = struct.pack("<4i", MAGIC, d, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the deviation-statistics features in double precision and applies the softmax head.
 * Weights format: see train.py. Output: one byte per record (argmax class, first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x31464E41 || d < 1 || F < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + 2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + d;
    const float *fmu = sd + d, *fsd = fmu + F;
    const float *W = fsd + F, *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    double *r = malloc(sizeof(double) * d);
    double *z = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double suma = 0, sumq = 0, s1 = 0, s2 = 0, sumprod = 0;
        double maxa = 0, maxdif = 0, minr = 1e300, maxr = -1e300;
        double cnt3 = 0, sc = 0;
        long h1 = d / 2, h2 = d - h1;
        for (int j = 0; j < d; j++) {
            r[j] = ((double)xi[j] - (double)mu[j]) / (double)sd[j];
            double a = fabs(r[j]);
            suma += a; sumq += r[j] * r[j];
            if (a > maxa) maxa = a;
            if (a > 3.0) cnt3 += 1.0;
            if (j < h1) s1 += r[j]; else s2 += r[j];
            if (r[j] < minr) minr = r[j];
            if (r[j] > maxr) maxr = r[j];
            if (j > 0) {
                double dif = fabs(r[j] - r[j - 1]);
                if (dif > maxdif) maxdif = dif;
                sumprod += r[j - 1] * r[j];
                if (r[j - 1] * r[j] < 0.0) sc += 1.0;
            }
        }
        double f[9] = {maxa, suma / d, sqrt(sumq / d), fabs(s2 / h2 - s1 / h1),
                       cnt3 / d, sc / (d - 1), sumprod / (d - 1), maxdif, maxr - minr};
        if (F != 9) { /* general head over stored F features */ }
        for (int t = 0; t < F; t++) z[t] = (f[t] - (double)fmu[t]) / (double)fsd[t];
        for (int c = 0; c < C; c++) {
            double acc = (double)b[c];
            for (int t = 0; t < F; t++) acc += z[t] * (double)W[(long)c * F + t];
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(r); free(z); free(s); free(wb); free(x);
    return 0;
}
```