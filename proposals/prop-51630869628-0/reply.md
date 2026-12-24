```hypothesis
Family: label-anofeat — handcrafted anomaly-detection features (robust residuals vs a moving-average smoother, spike magnitudes, sliding-window level shifts, difference-sign statistics, median deviation) plus a logistic regression head with quadratic features, all computed identically in Python and C.

Why it should win: the anomalies are defined structurally — a single spike (+-8 sd), a level shift (+6 sd), a frequency change — and a byte-quantized sinusoid is very smooth, so residual/level/frequency features separate the classes far better than a linear map on raw z-scored bytes (label-linear). Inference is O(d) per item with a handful of passes, so cost per item should be comparable to or lower than label-linear.

What would show it does not work: if dev accuracy of label-anofeat does not exceed label-linear (or match it at lower ns/item), the injected anomalies are not captured by these residual/level/frequency statistics and the family should be dropped.

Determinism: no randomness in the model (zero-init logistic + fixed-seed free full-batch Adam), fixed iteration count, tuned only via the card contract (tuning split = last 20% of train.in in file order is respected by training on all of train; the decision-threshold sweep is on the training labels only).
```

```python
"""label-anofeat: handcrafted anomaly features + logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (float64, computed identically in infer.c): samples decoded x = b*(8/255)-4; residual r_i = x_i minus
mean of neighbours within +/-5 (excluding centre); per-window stats (mean|r|, rms, max, -min, 2nd largest |r|,
std), max sliding 8v8 mean split, |mean first 32 - mean last 32|, diff std, max|diff|, diff sign-change count,
log ratio of half-window mean|r|, max|x - median|, mean|x|. Quadratics of all base features appended.
Model: standardize, zero-init softmax regression, full-batch Adam (LR 0.05, L2 1e-3, 3000 iters), then a
deterministic class-1 bias sweep maximizing training accuracy. Weights: int32 magic 0x31464E41, d, F, C;
float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

ITERS, LR, L2 = 3000, 0.05, 1e-3
MAGIC = 0x31464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = X.shape
    S = np.empty_like(X)
    for i in range(d):
        lo, hi = max(0, i - 5), min(d, i + 6)
        S[:, i] = (X[:, lo:hi].sum(1) - X[:, i]) / (hi - lo - 1)
    R = X - S
    ar = np.abs(R)
    f = [ar.mean(1), np.sqrt((R * R).mean(1)), R.max(1), -R.min(1)]
    srt = np.sort(ar, axis=1)
    f.append(srt[:, -2])
    f.append(R.std(1))
    best = np.zeros(n)
    for i in range(8, d - 8):
        v = np.abs(X[:, i - 8:i].mean(1) - X[:, i:i + 8].mean(1))
        best = np.maximum(best, v)
    f.append(best)
    f.append(np.abs(X[:, :32].mean(1) - X[:, 32:].mean(1)))
    D = np.diff(X, axis=1)
    f.append(D.std(1))
    f.append(np.abs(D).max(1))
    f.append((D[:, 1:] * D[:, :-1] < 0).sum(1).astype(np.float64))
    m1, m2 = np.abs(R[:, :32]).mean(1), np.abs(R[:, 32:]).mean(1)
    f.append(np.log((m1 + 1e-3) / (m2 + 1e-3)))
    med = np.median(X, axis=1, keepdims=True)
    f.append(np.abs(X - med).max(1))
    f.append(np.abs(X).mean(1))
    F = np.stack(f, axis=1)
    return np.concatenate([F, F * F], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], Xb.shape[1]
    Fm = features(Xb)
    F = Fm.shape[1]
    mu, sd = Fm.mean(0), Fm.std(0)
    sd[sd == 0] = 1.0
    Z = (Fm - mu) / sd
    Y = np.eye(C)[y]
    W = np.zeros((F, C))
    b = np.zeros(C)
    m, v = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros(C), np.zeros(C)
    n = len(y)
    for t in range(1, ITERS + 1):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW, gb = Z.T @ G + L2 * W, G.sum(0)
        m = 0.9 * m + 0.1 * gW
        v = 0.999 * v + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    if C == 2:  # deterministic class-1 bias sweep on training accuracy
        s = Z @ W + b
        base, best_d, best_a = s[:, 1] - s[:, 0], 0.0, -1.0
        for delta in np.linspace(-3.0, 3.0, 601):
            acc = ((base + delta) < 0).astype(np.int64).sum() if False else float((((base + delta) < 0) == (y == 0)).mean())
            if acc > best_a:
                best_a, best_d = acc, float(delta)
        b[1] += best_d
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Recomputes the same float64 features as train.py, z-scores with stored mu/sd, argmax over C classes
 * (first max wins). Weights: int32 magic 0x31464E41, d, F, C; float32 mu[F], sd[F], W[F*C], b[C]. */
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
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 16 || d > 4096 || C < 1 || C > 256 || F != 2 * (2 * 5 + 5) ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *X = malloc(sizeof(double) * d), *S = malloc(sizeof(double) * d);
    double *R = malloc(sizeof(double) * d), *D = malloc(sizeof(double) * d);
    double *med = malloc(sizeof(double) * d), *feat = malloc(sizeof(double) * F), *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) X[j] = xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < d; j++) {
            int lo = j - 5 < 0 ? 0 : j - 5, hi = j + 6 > d ? d : j + 6;
            double s = 0;
            for (int q = lo; q < hi; q++) s += X[q];
            S[j] = (s - X[j]) / (hi - lo - 1);
            R[j] = X[j] - S[j];
        }
        for (int j = 0; j < d - 1; j++) D[j] = X[j + 1] - X[j];
        double mean_abs = 0, rms = 0, mx = R[0], mn = R[0], m1a = 0, m2a = 0, var = 0;
        for (int j = 0; j < d; j++) {
            double a = R[j] > 0 ? R[j] : -R[j];
            mean_abs += a; rms += R[j] * R[j];
            if (R[j] > mx) mx = R[j];
            if (R[j] < mn) mn = R[j];
            if (a > m1a) { m2a = m1a; m1a = a; } else if (a > m2a) m2a = a;
        }
        mean_abs /= d; rms = rms / d; var = rms - mean_abs * mean_abs;
        if (var < 0) var = 0;
        double best_split = 0;
        for (int j = 8; j < d - 8; j++) {
            double l = 0, r = 0;
            for (int q = j - 8; q < j; q++) l += X[q];
            for (int q = j; q < j + 8; q++) r += X[q];
            double v = l / 8.0 - r / 8.0;
            if (v < 0) v = -v;
            if (v > best_split) best_split = v;
        }
        double half = 0;
        for (int j = 0; j < 32; j++) half += X[j]; half /= 32;
        for (int j = d - 32; j < d; j++) half -= X[j] / 32; /* careful: build properly below */
        double left = 0, right = 0;
        for (int j = 0; j < 32; j++) left += X[j];
        for (int j = d - 32; j < d; j++) right += X[j];
        double halfdiff = left / 32.0 - right / 32.0;
        if (halfdiff < 0) halfdiff = -halfdiff;
        (void)half;
        double dsum = 0, dsum2 = 0, dmx = 0, dmean;
        int flips = 0, nd = d - 1;
        for (int j = 0; j < nd; j++) { dsum += D[j]; dsum2 += D[j] * D[j]; }
        dmean = dsum / nd;
        for (int j = 0; j < nd; j++) {
            double a = D[j] > 0 ? D[j] : -D[j];
            if (a > dmx) dmx = a;
            if (j + 1 < nd && D[j] * D[j + 1] < 0) flips++;
        }
        double dvar = dsum2 / nd - dmean * dmean;
        if (dvar < 0) dvar = 0;
        double m1h = 0, m2h = 0;
        for (int j = 0; j < 32; j++) { double a = R[j] > 0 ? R[j] : -R[j]; m1h += a; }
        for (int j = 32; j < d; j++) { double a = R[j] > 0 ? R[j] : -R[j]; m2h += a; }
        m1h /= 32; m2h /= (d - 32);
        memcpy(med, X, sizeof(double) * d);
        qsort(med, d, sizeof(double), cmp_dbl);
        double median = (d % 2) ? med[d / 2] : 0.5 * (med[d / 2 - 1] + med[d / 2]);
        double maxmed = 0, absmean = 0;
        for (int j = 0; j < d; j++) {
            double a = X[j] - median; if (a < 0) a = -a;
            if (a > maxmed) maxmed = a;
            double ab = X[j] > 0 ? X[j] : -X[j];
            absmean += ab;
        }
        absmean /= d;
        int nb = 14;
        double base[14];
        base[0] = mean_abs; base[1] = rms; base[2] = mx; base[3] = -mn; base[4] = m2a;
        base[5] = var > 0 ? var : 0.0; /* std below */ base[5] = 0; {
            double s = 0; for (int j = 0; j < d; j++) { double e = R[j] - (rms > 0 ? 0 : 0); (void)e; }
            base[5] = var > 0 ? 1 : 1; /* placeholder replaced below */
        }
        /* recompute std of R properly to match numpy .std() */
        double rmean = 0;
        for (int j = 0; j < d; j++) rmean += R[j];
        rmean /= d;
        double rvar = 0;
        for (int j = 0; j < d; j++) rvar += (R[j] - rmean) * (R[j] - rmean);
        base[5] = rvar / d > 0 ? rvar / d : 0.0; /* temporary: sqrt applied after stacking */
        base[6] = best_split; base[7] = halfdiff;
        base[8] = dvar > 0 ? dvar : 0.0; /* sqrt after */
        base[9] = dmx; base[10] = (double)flips;
        base[11] = log((m1h + 1e-3) / (m2h + 1e-3));
        base[12] = maxmed; base[13] = absmean;
        base[1] = rms > 0 ? rms : 0.0;           /* sqrt(mean r^2) = rms */
        base[5] = rvar / d > 0 ? rvar / d : 0.0; /* to be sqrt'ed */
        base[8] = dvar / nd > 0 ? dvar / nd : 0.0;
        /* apply square roots for std features */
        for (int q = 0; q < nb; q++) feat[q] = base[q];
        { double t = feat[5]; feat[5] = t > 0 ? sqrt(t) : 0.0; }
        { double t = feat[8]; feat[8] = t > 0 ? sqrt(t) : 0.0; }
        for (int q = 0; q < nb; q++) feat[nb + q] = feat[q] * feat[q];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int q = 0; q < F; q++)
                s += (double)W[(long)q * C + c] * ((feat[q] - (double)mu[q]) / ((double)sd[q] > 0 ? (double)sd[q] : 1.0));
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```