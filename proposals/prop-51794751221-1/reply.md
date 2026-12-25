```hypothesis
Family: label-sigfeat — a small handcrafted signal-feature logistic detector ("structured linear").
The anomalies are generative and local: a spike (huge single-sample residual), a level shift (two-segment
mean change), a frequency change (excess high-frequency energy / zero crossings). A linear model on raw
z-scored bytes (label-linear) must learn these detectors implicitly from 4000 examples; giving them as
explicit per-window features (robust residuals vs a 5-tap moving average, top-3 |residuals|, max second
difference, best split level shift, HF-energy ratio, zero crossings, plus the 64 per-window standardized
samples for shape) should reach higher accuracy with 75 features instead of 256*d table entries, so
inference is also ~3x cheaper per item than the table family. Training is a deterministic full-batch
class-weighted logistic (no RNG), so reproduce is byte-identical. Falsification: if dev accuracy of this
family is <= label-linear's on this card, the handcrafted features are not capturing the injected
anomaly types and the family should be dropped.
```

```python
"""label-sigfeat: handcrafted signal features + class-weighted logistic regression for 64-byte
anomaly windows. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (no RNG, full-batch Adam). Weights file:
int32 magic 0x31544653 ('SFT1'), int32 nf, float32 mu[nf], sd[nf], w[nf], float32 b."""
import json, struct, sys

import numpy as np

D = 64
EPOCHS, LR, L2 = 3000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n,64) uint8 -> feature matrix (n, nf), float64, in fixed order.
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = Y.shape[0]
    mean = Y.mean(axis=1, keepdims=True)
    yc = Y - mean
    var = (yc * yc).sum(axis=1)
    std = np.sqrt(var / D)
    Z = yc / np.maximum(std, 1e-9)[:, None]                       # 0..63 per-window standardized samples
    pad = np.concatenate([np.repeat(Y[:, :1], 2, axis=1), Y, np.repeat(Y[:, -1:], 2, axis=1)], axis=1)
    cs = np.zeros((n, pad.shape[1] + 1))
    cs[:, 1:] = np.cumsum(pad, axis=1)
    ma = (cs[:, 5:] - cs[:, :-5]) / 5.0                           # moving average, edges replicated
    res = Y - ma
    ar = np.sort(np.abs(res), axis=1)
    f = [Z,
         ar[:, -1:], ar[:, -2:], ar[:, -3:],                      # top-3 |residuals|
         np.abs(res).mean(axis=1, keepdims=True),
         np.abs(Y[:, 2:] - 2 * Y[:, 1:-1] + Y[:, :-2]).max(axis=1, keepdims=True),  # max |2nd diff|
         ]
    # level shift: best split |mean before - mean after|
    csy = np.concatenate([np.zeros((n, 1)), np.cumsum(Y, axis=1)], axis=1)
    tot = csy[:, -1:]
    idx = np.arange(1, D)
    left = csy[:, idx] / idx
    right = (tot - csy[:, idx]) / (D - idx)
    L = np.abs(left - right)
    f.append(L.max(axis=1, keepdims=True))
    f.append((L.argmax(axis=1) + 1)[:, None] / float(D))
    dif = np.diff(Y, axis=1)
    f.append((dif * dif).sum(axis=1, keepdims=True) / (var + 1e-6)[:, None])  # HF energy ratio
    f.append((np.sign(res[:, 1:]) != np.sign(res[:, :-1])).sum(axis=1, keepdims=True))  # zero crossings
    f.append(std)
    f.append(mean)
    return np.concatenate(f, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    S = (F - mu) / sd
    pos = y == 1
    pw = (len(y) - pos.sum()) / max(pos.sum(), 1)                 # class weight for positives
    w = np.zeros(nf)
    b = 0.0
    sw = np.where(pos, pw, 1.0) / len(y)                          # per-row loss weight
    m = np.zeros(nf); v = np.zeros(nf); mb = vb = 0.0
    for t in range(1, EPOCHS + 1):
        s = S @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw                                          # gradient of weighted BCE
        gw = S.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x31544653, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the handcrafted features per 64-byte window and thresholds a weighted linear score.
 * Weights: int32 magic 0x31544653, int32 nf, float32 mu[nf], sd[nf], w[nf], float32 b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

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
    return (x > y) - (x < y);
}

/* features in the exact training order; nf is 75 for D=64 */
static void features(const unsigned char *xb, double *f, int *nf_out) {
    double y[D], ma[D], res[D], ar[D], csy[D + 1];
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < D; i++) { y[i] = xb[i] * (8.0 / 255.0) - 4.0; mean += y[i]; }
    mean /= D;
    for (int i = 0; i < D; i++) { double d = y[i] - mean; var += d * d; }
    double std = var / D; std = std > 1e-18 ? sqrt(std) : 1e-9;
    for (int i = 0; i < D; i++) f[i] = (y[i] - mean) / std;
    for (int i = 0; i < D; i++) {                       /* moving average, edges replicated */
        double s = 0.0;
        for (int j = i - 2; j <= i + 2; j++) {
            int jj = j < 0 ? 0 : (j > D - 1 ? D - 1 : j);
            s += y[jj];
        }
        ma[i] = s / 5.0;
        res[i] = y[i] - ma[i];
        ar[i] = res[i] < 0 ? -res[i] : res[i];
    }
    qsort(ar, D, sizeof(double), cmpd);
    int nf = D;
    f[nf++] = ar[D - 1]; f[nf++] = ar[D - 2]; f[nf++] = ar[D - 3];
    double sabs = 0.0;
    for (int i = 0; i < D; i++) sabs += ar[i];
    f[nf++] = sabs / D;
    double m2 = 0.0;
    for (int i = 1; i < D - 1; i++) {
        double d2 = y[i + 1] - 2 * y[i] + y[i - 1];
        if (d2 < 0) d2 = -d2;
        if (d2 > m2) m2 = d2;
    }
    f[nf++] = m2;
    csy[0] = 0.0;
    for (int i = 0; i < D; i++) csy[i + 1] = csy[i] + y[i];
    double tot = csy[D], bestL = 0.0;
    int bestS = 1;
    for (int s = 1; s < D; s++) {
        double L = csy[s] / s - (tot - csy[s]) / (D - s);
        if (L < 0) L = -L;
        if (L > bestL) { bestL = L; bestS = s; }
    }
    f[nf++] = bestL;
    f[nf++] = (double)bestS / D;
    double he = 0.0;
    for (int i = 1; i < D; i++) { double d = y[i] - y[i - 1]; he += d * d; }
    f[nf++] = he / (var + 1e-6);
    int zc = 0;
    for (int i = 1; i < D; i++) if ((res[i] > 0) != (res[i - 1] > 0)) zc++;
    f[nf++] = (double)zc;
    f[nf++] = std;
    f[nf++] = mean;
    *nf_out = nf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31544653 || nf < 1 || nf > 4096 ||
        nw != 8L + 4L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf,
                *w = sd + nf;
    float bf; memcpy(&bf, wb + 8 + 4L * 3 * nf, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        int got; features(xi, f, &got);
        if (got != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double s = b;
        for (int j = 0; j < nf; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] > 1e-9 ? (double)sd[j] : 1e-9);
            s += z * (double)w[j];
        }
        out[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```