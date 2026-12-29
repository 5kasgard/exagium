```hypothesis
Family: label-featlin — a feature-based linear model. Instead of a per-byte lookup table on raw bytes
(what label-linear uses), train.py computes 12 robust signal-shape statistics per 64-sample window
(mean, std, diff-energy, max second-difference spike score, median deviation, half-window level shift,
trend slope, range, tail fraction, lag-1 autocorrelation), z-scores them on train, and fits a
class-weighted logistic regression. These features directly expose the three injected anomaly modes
(spike → max|d2| and median deviation; level shift → half-window mean gap and slope; frequency change →
diff-energy and autocorrelation), which a per-byte linear table can only capture weakly. infer.c
recomputes the same features in double precision and does one 12x2 dot product, so per-item cost stays
far below any table model (no 64 table lookups per class). Falsification: if dev accuracy of featlin is
not above label-linear's (and its ns/item not clearly lower), the features are not capturing the
anomaly modes and the family should be dropped.
```

```python
"""label-featlin: handcrafted signal-feature linear model for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (12, computed identically in infer.c, double precision):
 0 mean, 1 std, 2 mean|d1|, 3 std(d1), 4 mean|d2|, 5 max|d2|, 6 max|x-median|,
 7 mean(x[32:])-mean(x[:32]), 8 LSQ slope, 9 max-min, 10 frac(|x-mu|>2.5sd), 11 lag-1 autocorr.
Class-weighted logistic regression (Adam, full batch). Weights format:
 int32 magic 0x464C5431, nf, C; float32 fmean[nf], fsd[nf], W[nf][C], b[C]."""
import json, math, os, struct, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    n = x.shape[1]
    mu = x.mean(1)
    sd = x.std(1)
    nsd = sd + 1e-9
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, axis=2) if False else np.diff(x, n=2, axis=1)
    med = np.median(x, axis=1)
    i = np.arange(n) - (n - 1) / 2.0
    cx = (x - mu[:, None]) / nsd[:, None]
    return np.stack([
        mu,
        sd,
        np.abs(d1).mean(1),
        d1.std(1),
        np.abs(d2).mean(1),
        np.abs(d2).max(1),
        np.abs(x - med[:, None]).max(1),
        x[:, n // 2:].mean(1) - x[:, :n // 2].mean(1),
        ((x - mu[:, None]) * i).sum(1) / (i * i).sum(),
        x.max(1) - x.min(1),
        (np.abs(x - mu[:, None]) > 2.5 * nsd[:, None]).mean(1),
        (cx[:, :-1] * cx[:, 1:]).mean(1),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    fm = F.mean(0)
    fs = F.std(0)
    fs[fs < 1e-12] = 1.0
    Z = ((F - fm) / fs).astype(np.float64)
    n, nf = Z.shape
    # class weights (inverse frequency, normalized)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = n / (C * np.maximum(cnt, 1.0))
    sw = w[y]
    sw /= sw.mean()
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, EPOCHS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None] / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x464C5431, nf, C)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin infer: ./infer weights.bin in.rec N
 * Recomputes the 12 signal features (identical formulas to train.py, double precision),
 * z-scores them, takes argmax over C linear scores. Weights: int32 magic 0x464C5431, nf, C;
 * float32 fmean[nf], fsd[nf], W[nf][C], b[C]. Output: one 1-byte record (class) per input. */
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define NF 12

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x54 || wb[2] != 0x4C || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf, C;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf != NF || C < 2 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 12L + 4L * (2 * nf + (long)nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fm = (const float *)(wb + 12), *fs = fm + nf;
    const float *W = fs + nf, *bb = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * 64);
    double f[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        long n = 64;
        double mu = 0, var = 0, mn = 1e30, mx = -1e30;
        for (long j = 0; j < n; j++) { xs[j] = xi[j]; mu += xs[j]; }
        mu /= n;
        for (long j = 0; j < n; j++) {
            double c = xs[j] - mu; var += c * c;
            if (xs[j] < mn) mn = xs[j];
            if (xs[j] > mx) mx = xs[j];
        }
        double sd = sqrt(var / n), nsd = sd + 1e-9;
        double mad1 = 0, vd1 = 0, mad2 = 0, md2 = 0;
        double d1[63], d2[62];
        for (long j = 0; j < n - 1; j++) { d1[j] = xs[j + 1] - xs[j]; mad1 += fabs(d1[j]); vd1 += d1[j] * d1[j]; }
        mad1 /= (n - 1); vd1 = vd1 / (n - 1) - 0; /* std of d1 below */
        double m1 = 0; for (long j = 0; j < n - 1; j++) m1 += d1[j]; m1 /= (n - 1);
        double sd1 = 0; for (long j = 0; j < n - 1; j++) { double c = d1[j] - m1; sd1 += c * c; } sd1 = sqrt(sd1 / (n - 1));
        for (long j = 0; j < n - 2; j++) { d2[j] = xs[j + 2] - 2 * xs[j + 1] + xs[j]; mad2 += fabs(d2[j]); if (fabs(d2[j]) > md2) md2 = fabs(d2[j]); }
        mad2 /= (n - 2);
        /* median: sort ascending, average of elements 31 and 32 */
        qsort(xs, n, sizeof(double), cmp_dbl);
        double med = 0.5 * (xs[31] + xs[32]);
        double mdev = 0;
        for (long j = 0; j < n; j++) { double a = fabs(xi[j] - med); if (a > mdev) mdev = a; }
        double half = 0, slope = 0, tail = 0, ac = 0;
        for (long j = 0; j < n / 2; j++) half += (double)xi[j + n / 2] - (double)xi[j];
        half /= (n / 2);
        double denom = 0, num = 0;
        for (long j = 0; j < n; j++) {
            double ii = j - (n - 1) / 2.0, cx = (xi[j] - mu) / nsd;
            num += cx * ii; denom += ii * ii;
            if (fabs(xi[j] - mu) > 2.5 * nsd) tail += 1.0;
            if (j < n - 1) ac += cx * ((xi[j + 1] - mu) / nsd);
        }
        slope = num / denom; tail /= n; ac /= (n - 1);
        f[0] = mu; f[1] = sd; f[2] = mad1; f[3] = sd1; f[4] = mad2; f[5] = md2;
        f[6] = mdev; f[7] = half; f[8] = slope; f[9] = mx - mn; f[10] = tail; f[11] = ac;
        for (int j = 0; j < NF; j++) f[j] = (f[j] - (double)fm[j]) / (double)fs[j];
        for (int c = 0; c < C; c++) {
            double sc = (double)bb[c];
            for (int j = 0; j < NF; j++) sc += f[j] * (double)W[(long)j * C + c];
            s[c] = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```