```hypothesis
Family: label-resfeat — a small hand-crafted residual-feature logistic model for anomaly windows.
The three injected anomaly types (spike ±8 sd, level shift +6 sd, frequency change) are each captured by
a robust statistic of the decoded 64 samples: max|MAD-scaled residual| and max|first difference| (spike),
half-window mean difference and mean |residual| / tail fraction (shift), total variation and zero-crossing
rate of the median-centered signal (frequency change). A 7-feature standardized logistic model (trained by
deterministic full-batch Adam, no RNG at all) should beat a linear model on raw bytes, which cannot express
phase-invariant frequency/shift statistics. Failure mode: if sinusoid phase/amplitude variation makes these
statistics overlap heavily between classes, dev accuracy will fall to the majority floor (~89.5%), showing
the features do not separate the classes.
```

```python
"""label-resfeat: robust residual-feature logistic regression for fixed-size anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (float64, computed identically in infer.c):
  0 max |(x-med)/s|                    1 mean |(x-med)/s|
  2 fraction of |(x-med)/s| > 3        3 (mean x[32:] - mean x[:32]) / s
  4 mean |diff(x)| / s                 5 zero-crossing rate of (x - med)
  6 max |diff(x)| / s
where med = median(x), s = 1.4826 * median(|x - med|). Logistic model on standardized features,
full-batch Adam, L2 on weights. Weights file: int32 magic 0x31524546, nf, then float32
mu[nf], sd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

NF = 7
MAGIC = 0x31524546  # "FER1"
STEPS, LR, L2 = 4000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    s = np.maximum(1.4826 * mad, 1e-9)
    r = (x - med) / s
    d = np.diff(x, axis=1)
    f = np.empty((x.shape[0], NF), np.float64)
    f[:, 0] = np.abs(r).max(axis=1)
    f[:, 1] = np.abs(r).mean(axis=1)
    f[:, 2] = (np.abs(r) > 3.0).mean(axis=1)
    f[:, 3] = (x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)) / s[:, 0]
    f[:, 4] = np.abs(d).mean(axis=1) / s[:, 0]
    f[:, 5] = ((x[:, 1:] - med) * (x[:, :-1] - med) < 0).mean(axis=1)
    f[:, 6] = np.abs(d).max(axis=1) / s[:, 0]
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.maximum(sd, 1e-9)
    Z = (F - mu) / sd
    n = Z.shape[0]
    w = np.zeros(NF)
    b = 0.0
    m = np.zeros(NF); v = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes robust residual features (identical to train.py),
 * applies a standardized logistic model, writes N one-byte class records to stdout.
 * Weights: int32 magic 0x31524546, nf; float32 mu[nf], sd[nf], w[nf], b. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) { /* partial copy, sorts in place */
    qsort(v, n, sizeof(double), cmpd);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static const double *FEAT(const unsigned char *xi, int d, double *f) {
    double *x = malloc(sizeof(double) * d), *tmp = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) x[i] = xi[i] / 255.0 * 8.0 - 4.0;
    memcpy(tmp, x, sizeof(double) * d);
    double med = median(tmp, d);
    for (int i = 0; i < d; i++) tmp[i] = fabs(x[i] - med);
    double mad = median(tmp, d);
    double s = 1.4826 * mad; if (s < 1e-9) s = 1e-9;
    double aabs = 0.0, tail = 0.0;
    for (int i = 0; i < d; i++) {
        double r = fabs((x[i] - med) / s);
        aabs += r;
        if (r > 3.0) tail += 1.0;
    }
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < d / 2; i++) m1 += x[i];
    for (int i = d / 2; i < d; i++) m2 += x[i];
    m1 /= d / 2; m2 /= (d - d / 2);
    double tv = 0.0, dmax = 0.0, zc = 0.0;
    for (int i = 0; i + 1 < d; i++) {
        double dd = x[i + 1] - x[i];
        tv += fabs(dd);
        if (fabs(dd) > dmax) dmax = fabs(dd);
        if ((x[i] - med) * (x[i + 1] - med) < 0) zc += 1.0;
    }
    f[0] = 0.0; /* max |r| */
    for (int i = 0; i < d; i++) { double r = fabs((x[i] - med) / s); if (r > f[0]) f[0] = r; }
    f[1] = aabs / d;
    f[2] = tail / d;
    f[3] = (m2 - m1) / s;
    f[4] = (tv / (d - 1)) / s;
    f[5] = zc / (d - 1);
    f[6] = dmax / s;
    free(x); free(tmp);
    return f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x46 || wb[1] != 0x45 || wb[2] != 0x52 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > 64 || nw != 8 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    float b;
    memcpy(&b, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        FEAT(x + pos + 4, (int)k, f);
        pos += 4 + k;
        double z = b;
        for (int j = 0; j < nf; j++) z += w[j] * (float)((f[j] - mu[j]) / sd[j]);
        unsigned char cls = z > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```