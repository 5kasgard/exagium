```hypothesis
Family: label-ar2 (semi-parametric AR(2) residual features + logistic head). A clean noisy sinusoid of any
frequency/phase/amplitude satisfies an AR(2) model almost exactly, so a per-window least-squares AR(2) fit
leaves only quantization noise as residual. Injected anomalies break this: a spike gives one huge residual,
a level shift gives a biased/drifting residual (large |running sum|), a frequency change inflates residual
energy and leaves structured (autocorrelated) residuals. Seven scale-invariant features (top-2 |residuals|,
|mean residual|, residual RMS, max |cumulative residual|, lag-1 residual autocorrelation, max first
difference) feed a class-balanced logistic regression. Unlike label-linear, which must learn phase-aligned
templates from 4000 windows, this uses the known generative structure, so it should beat it on accuracy at
far lower cost (O(d) per item, ~7 weights). Falsification: if dev accuracy of this family is <= label-linear
or below the ~0.895 majority floor gap expected, the residual features are not separating the anomaly types.
```

```python
"""label-ar2: per-window AR(2) residual anomaly features + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy only)
Weights format: int32 magic 0x31415241 ('ARA1'), int32 d, int32 nfeat; then (nfeat+1) float64:
bias followed by feature weights. infer.c recomputes the identical features from raw bytes."""
import json, struct, sys

import numpy as np

NF = 7
RIDGE, ITERS = 1e-3, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    Y = X * (8.0 / 255.0) - 4.0
    mu = Y.mean(axis=1, keepdims=True)
    sd = Y.std(axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    Z = (Y - mu) / sd
    z0, z1, z2 = Z[:, 2:], Z[:, 1:-1], Z[:, :-2]
    s11 = (z1 * z1).sum(1) + 1e-9
    s22 = (z2 * z2).sum(1) + 1e-9
    s12 = (z1 * z2).sum(1)
    b1 = (z0 * z1).sum(1)
    b2 = (z0 * z2).sum(1)
    det = s11 * s22 - s12 * s12
    ok = np.abs(det) > 1e-12
    a1 = np.where(ok, (b1 * s22 - b2 * s12) / np.where(ok, det, 1.0), 0.0)
    a2 = np.where(ok, (s11 * b2 - s12 * b1) / np.where(ok, det, 1.0), 0.0)
    E = z0 - a1[:, None] * z1 - a2[:, None] * z2
    m = d - 2
    A = np.abs(E)
    S = np.sort(A, axis=1)
    f = np.empty((n, NF))
    f[:, 0] = S[:, -1]
    f[:, 1] = S[:, -2]
    meanE = E.mean(axis=1)
    f[:, 2] = np.abs(meanE)
    f[:, 3] = np.sqrt((E * E).mean(axis=1))
    f[:, 4] = np.abs(np.cumsum(E, axis=1)).max(axis=1)
    num = (E[:, 1:] * E[:, :-1]).sum(1)
    f[:, 5] = num / ((E * E).sum(1) + 1e-12)
    f[:, 6] = np.abs(np.diff(Z, axis=1)).max(axis=1)
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = features(X)
    A = np.concatenate([np.ones((n, 1)), F], axis=1)
    npos = float((y == 1).sum())
    cpos = (n - npos) / max(npos, 1.0)
    sw = np.where(y == 1, cpos, 1.0)
    w = np.zeros(NF + 1)
    for _ in range(ITERS):
        s = np.clip(A @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        g = A.T @ (sw * (p - y)) + RIDGE * w
        Wd = sw * p * (1.0 - p)
        H = A.T @ (A * Wd[:, None]) + RIDGE * np.eye(NF + 1)
        w = w - np.linalg.solve(H, g)
    out = struct.pack("<iii", 0x31415241, 64, NF) + w.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ar2 inference: ./infer weights.bin in.rec N
 * Recomputes the AR(2) residual features of train.py in double precision and applies the
 * exported logistic weights. Output record: 1 byte, the class (score > 0 -> 1). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 7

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

static int feats(const unsigned char *xb, int d, double *f) {
    double *z = malloc(sizeof(double) * d);
    double mu = 0.0;
    for (int i = 0; i < d; i++) mu += (double)xb[i] * (8.0 / 255.0) - 4.0;
    mu /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) {
        double v = (double)xb[i] * (8.0 / 255.0) - 4.0 - mu;
        var += v * v;
    }
    var /= d;
    double sd = sqrt(var);
    if (sd < 1e-12) sd = 1.0;
    for (int i = 0; i < d; i++) z[i] = ((double)xb[i] * (8.0 / 255.0) - 4.0 - mu) / sd;
    double s11 = 1e-9, s22 = 1e-9, s12 = 0.0, b1 = 0.0, b2 = 0.0;
    for (int t = 2; t < d; t++) {
        double a = z[t - 1], bb = z[t - 2], c = z[t];
        s11 += a * a; s22 += bb * bb; s12 += a * bb; b1 += c * a; b2 += c * bb;
    }
    double det = s11 * s22 - s12 * s12, a1 = 0.0, a2 = 0.0;
    if (fabs(det) > 1e-12) { a1 = (b1 * s22 - b2 * s12) / det; a2 = (s11 * b2 - s12 * b1) / det; }
    int m = d - 2;
    double *e = malloc(sizeof(double) * m);
    for (int t = 2; t < d; t++) e[t - 2] = z[t] - a1 * z[t - 1] - a2 * z[t - 2];
    double max1 = 0.0, max2 = 0.0, se2 = 0.0, meanE = 0.0, cum = 0.0, cummax = 0.0;
    for (int i = 0; i < m; i++) {
        double ae = fabs(e[i]);
        if (ae > max1) { max2 = max1; max1 = ae; } else if (ae > max2) max2 = ae;
        meanE += e[i]; se2 += e[i] * e[i];
        cum += e[i]; if (fabs(cum) > cummax) cummax = fabs(cum);
    }
    meanE /= m;
    double num = 0.0;
    for (int i = 1; i < m; i++) num += e[i] * e[i - 1];
    f[0] = max1; f[1] = max2; f[2] = fabs(meanE); f[3] = sqrt(se2 / m);
    f[4] = cummax; f[5] = num / (se2 + 1e-12);
    double md = 0.0;
    for (int i = 1; i < d; i++) {
        double q = fabs(z[i] - z[i - 1]);
        if (q > md) md = q;
    }
    f[6] = md;
    free(z); free(e);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t nf = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (magic != 0x31415241 || d < 3 || nf != NF ||
        nw != 16 + 8L * (nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    double w[NF + 1];
    memcpy(w, wb + 16, sizeof(w));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double f[NF];
        feats(xi, d, f);
        double s = w[0];
        for (int j = 0; j < NF; j++) s += w[j + 1] * f[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```