```hypothesis
Family: resid-tpl — a per-position robust template + residual-feature linear classifier.
Idea: normal windows are smooth noisy sinusoids, so a per-position median/MAD template explains them well; the three injected anomaly types (spike, level shift, frequency change) each leave a characteristic signature in the standardized residual sequence r_t. I compute 8 cheap residual features (max|r|, tail counts, mean, half-mean difference, CUSUM max, RMS, max first difference, second tail count) and train a deterministic full-batch logistic layer on top.
Why it should do well: the features directly encode the three anomaly mechanisms, so a linear separator should be near-Bayes; inference is one pass of 64 subtractions plus O(d) feature math — far cheaper than the 0.98-front models (~5k-500k instr/item), so it should either beat label-linear's accuracy or match it at a few hundred instructions per item.
What would show it does not: if dev accuracy stays near the 0.905 majority floor or below label-linear, the residual template misses the frequency-change mode (or MAD scaling is unstable) and the family should be dropped.
```

```python
"""resid-tpl: robust per-position template + residual-feature logistic classifier for binary
label tasks with fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, full-batch)
Per position j: robust center mu_j = median, scale s_j = 1.4826*MAD (floored). Residuals
r = (x - mu)*inv_sd; 8 features: max|r|, #( |r|>3 ), mean r, mean(half2)-mean(half1),
max |cumsum r|, RMS r, max |r_t - r_{t-1}|, #( |r|>2 ). Standardized features feed an
L2 logistic layer trained by full-batch Adam (no shuffling -> byte-identical reruns).
weights.bin: int32 magic 0x52464531, int32 d, int32 K; float32 mu[d], inv_sd[d],
fmean[K], finv[K], w[K], bias."""
import json, struct, sys

import numpy as np

MAGIC = 0x52464531
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(R):
    n, d = R.shape
    a = np.abs(R)
    f0 = a.max(axis=1)
    f1 = (a > 3.0).sum(axis=1).astype(np.float64)
    f2 = R.mean(axis=1)
    h = d // 2
    f3 = R[:, h:].mean(axis=1) - R[:, :h].mean(axis=1)
    f4 = np.abs(np.cumsum(R, axis=1)).max(axis=1)
    f5 = np.sqrt((R * R).mean(axis=1))
    f6 = np.abs(np.diff(R, axis=1)).max(axis=1) if d > 1 else np.zeros(n)
    f7 = (a > 2.0).sum(axis=1).astype(np.float64)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    mu = np.median(X, axis=0)
    mad = np.median(np.abs(X - mu), axis=0) * 1.4826
    inv = 1.0 / np.maximum(mad, 1e-3)
    R = (X - mu) * inv
    F = feats(R)
    fm = F.mean(axis=0)
    fs = F.std(axis=0)
    fs = np.where(fs < 1e-9, 1.0, fs)
    Z = (F - fm) / fs
    n = Z.shape[0]
    w = np.zeros(Z.shape[1])
    b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, Z.shape[1])
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* resid-tpl inference: ./infer weights.bin in.rec N
 * weights.bin: int32 magic, d, K; float32 mu[d], inv_sd[d], fmean[K], finv[K], w[K], bias.
 * Per record of d bytes: r_j = (x_j - mu_j)*inv_sd_j; 8 residual features; standardized
 * dot product with w; class 1 iff score > 0. Output: 4-byte LE length 1 + one class byte. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "RFE1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, K;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4);
    if (d < 1 || d > 65536 || K != 8 || nw != 12L + 4L * (2L * d + 3L * K + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *inv = mu + d;
    const float *fm = inv + d, *fis = fm + K, *w = fis + K;
    float bias; memcpy(&bias, w + K, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    double *r = malloc(sizeof(double) * d);
    unsigned char cls[1];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *xi = x + pos + 4; pos += 4 + k;
        double s = 0.0, sabs = 0.0, sr2 = 0.0, sh1 = 0.0, sh2 = 0.0, cs = 0.0, csmax = 0.0;
        double f0 = 0.0, f6 = 0.0, prev = 0.0;
        int f1 = 0, f7 = 0;
        for (int j = 0; j < d; j++) {
            r[j] = ((double)xi[j] - (double)mu[j]) * (double)inv[j];
            double a = fabs(r[j]);
            if (a > f0) f0 = a;
            if (a > 3.0) f1++;
            if (a > 2.0) f7++;
            s += r[j]; sabs += a; sr2 += r[j] * r[j];
            if (j < d / 2) sh1 += r[j]; else sh2 += r[j];
            cs += r[j]; if (fabs(cs) > csmax) csmax = fabs(cs);
            if (j > 0) { double dd = fabs(r[j] - prev); if (dd > f6) f6 = dd; }
            prev = r[j];
        }
        double n1 = d, h = d / 2, h2 = d - h;
        double F[8];
        F[0] = f0;
        F[1] = (double)f1;
        F[2] = s / n1;
        F[3] = sh2 / h2 - sh1 / h;
        F[4] = csmax;
        F[5] = sqrt(sr2 / n1);
        F[6] = f6;
        F[7] = (double)f7;
        double score = bias;
        for (int q = 0; q < K; q++)
            score += (double)w[q] * ((F[q] - (double)fm[q]) * (double)fis[q]);
        cls[0] = score > 0.0 ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```