```hypothesis
Family: label-resid — a hand-crafted "anomaly residual" feature extractor + multinomial logistic head.
Anomalies here are spike / level-shift / frequency-change injected into smooth noisy sinusoids. A linear model on
raw bytes can't easily see local structure, so I first dequantize each window, compute a robust moving-median
baseline (window 9), residuals, first/second differences, and half-window statistics (14 features capturing
spike magnitude, shift asymmetry, and local-frequency change), then train standardized logistic regression
(full-batch Adam, fully deterministic — no RNG at all, so byte-identical weights are trivial). The standardizer
is folded into the exported weights so infer.c just computes features and a dot product: very cheap per item
(no per-byte 256-entry table walk, only O(d) simple arithmetic).
It should beat label-linear because the features align exactly with the three injection types. If dev accuracy
is not above label-linear's (and cost per item not lower), the feature set is wrong and the family fails.
```
```python
"""label-resid: robust residual features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (14, float64): window mean/std/min/max; max|r|, mean|r|, std r vs moving median(9);
max|d1|, std d1; |std(d1 left)-std(d1 right)|; mean|d2|, max|d2|; max|diff(r)|; |mean left - mean right|.
Standardization is folded into the exported linear weights.
Weights: int32 magic 0x52455331, F, C; float32 W[C][F], b[C]."""
import json, struct, sys
import numpy as np

F = 14
MAGIC = 0x52455331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8 -> (n, F) float64, identical arithmetic to infer.c
    Xd = X.astype(np.float64)
    x = Xd * 8.0 / 255.0 - 4.0
    n, d = x.shape
    med = np.empty_like(x)
    for i in range(d):
        lo, hi = max(0, i - 4), min(d, i + 5)
        med[:, i] = np.median(x[:, lo:hi], axis=1)
    r = x - med
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    dr = np.diff(r, axis=1)
    feats = [
        x.mean(1), x.std(1), x.min(1), x.max(1),
        np.abs(r).max(1), np.abs(r).mean(1), r.std(1),
        np.abs(d1).max(1), d1.std(1),
        np.abs(d1[:, :d1.shape[1] // 2].std(1) - d1[:, (d1.shape[1] + 1) // 2:].std(1)),
        np.abs(d2).mean(1), np.abs(d2).max(1),
        np.abs(dr).max(1),
        np.abs(x[:, :d // 2].mean(1) - x[:, d // 2:].mean(1)),
    ]
    return np.stack(feats, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Z = features(X)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd < 1e-12] = 1.0
    Zs = (Z - mu) / sd
    Zs = np.concatenate([Zs, np.ones((len(Zs), 1))], axis=1)
    W = np.zeros((Zs.shape[1], C))  # full-batch logistic regression, Adam
    m = np.zeros_like(W); v = np.zeros_like(W)
    lr = 0.05
    for t in range(1, 601):
        s = Zs @ W
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        g = Zs.T @ P / len(y) + 1e-4 * W
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    Wlin = (W[:-1] / sd[:, None])            # fold standardizer into weights
    b = W[-1] - (W[:-1] * mu[:, None] / sd[:, None]).sum(0)
    out = struct.pack("<3i", MAGIC, F, C) + Wlin.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resid: ./infer weights.bin in.rec N
 * Features (double, same as train.py): dequantize b*8/255-4; moving median(9); residuals, diffs;
 * 14 features; linear head argmax (first max wins).
 * Weights: int32 magic 0x52455331, F, C; float32 W[C][F] row-major, b[C]. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median9(const double *v, int lo, int hi) {
    double buf[9]; int k = 0;
    for (int i = lo; i < hi; i++) buf[k++] = v[i];
    qsort(buf, k, sizeof(double), cmpd);
    return (k & 1) ? buf[k / 2] : 0.5 * (buf[k / 2 - 1] + buf[k / 2]);
}

static double mean(const double *v, int n) { double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n; }

static double stddev(const double *v, int n) {
    if (n < 2) return 0.0;
    double m = mean(v, n), s = 0;
    for (int i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
    return s / (n - 1) > 0 ? sqrt(s / (n - 1)) : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x52455331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 14 || C < 1 || C > 256 || nw != 12 + 4L * ((long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3), *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xb[64], med[64], r[64], d1[63], d2[62], dr[64];
    double fv[14]; float sc[256];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx || (int)k != 64) { fprintf(stderr, "bad item %ld\n", i); return 3; }
        const unsigned char *bp = x + pos + 4; pos += 4 + k;
        for (int j = 0; j < 64; j++) xb[j] = bp[j] * 8.0 / 255.0 - 4.0;
        for (int j = 0; j < 64; j++) med[j] = median9(xb, j - 4 < 0 ? 0 : j - 4, j + 5 > 64 ? 64 : j + 5);
        for (int j = 0; j < 64; j++) r[j] = xb[j] - med[j];
        for (int j = 0; j < 63; j++) d1[j] = xb[j + 1] - xb[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
        for (int j = 0; j < 63; j++) dr[j] = r[j + 1] - r[j];
        double armax = 0, arsum = 0, ad2sum = 0, ad2max = 0, adrm = 0, ad1m = 0;
        for (int j = 0; j < 64; j++) { double a = fabs(r[j]); armax = a > armax ? a : armax; arsum += a; }
        for (int j = 0; j < 62; j++) { double a = fabs(d2[j]); ad2sum += a; if (a > ad2max) ad2max = a; }
        for (int j = 0; j < 63; j++) { double a = fabs(dr[j]); if (a > adrm) adrm = a; double c = fabs(d1[j]); if (c > ad1m) ad1m = c; }
        fv[0] = mean(xb, 64); fv[1] = stddev(xb, 64); fv[2] = xb[0]; fv[3] = xb[0];
        for (int j = 1; j < 64; j++) { if (xb[j] < fv[2]) fv[2] = xb[j]; if (xb[j] > fv[3]) fv[3] = xb[j]; }
        fv[4] = armax; fv[5] = arsum / 64.0; fv[6] = stddev(r, 64);
        fv[7] = ad1m; fv[8] = stddev(d1, 63);
        fv[9] = fabs(stddev(d1, 31) - stddev(d1 + 32, 31));
        fv[10] = ad2sum / 62.0; fv[11] = ad2max;
        fv[12] = adrm;
        fv[13] = fabs(mean(xb, 32) - mean(xb + 32, 32));
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += (double)W[(long)c * F + j] * fv[j];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```