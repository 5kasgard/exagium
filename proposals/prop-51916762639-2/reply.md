```hypothesis
Family: label-resid ("residual-template logistic"): model the normal window as a per-position median template (sinusoids are near-deterministic, so the median across training windows recovers the base waveform), then classify with logistic regression on handcrafted residual features — max |residual| (spike), max |first difference of residual| (spike edge), signed and absolute half-window residual means (level shift), residual std and max |second difference of raw signal| (frequency change). Anomalies are by construction deviations from the clean sinusoid, so a robust template plus residual statistics should separate classes with far fewer parameters than a learned table model, beating label-linear's accuracy (a linear table model cannot easily express max/difference operators) at lower inference cost (a few passes over 64 bytes, no 64x256 table lookups). Falsification: if dev accuracy of label-resid is below label-linear (or the majority floor of ~0.895), the residual features do not capture the injected anomaly types and the family fails.
```

```python
"""label-resid: robust per-position median template + residual-feature logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Weights: int32 magic 0x52455331, F, d, 0; float32 tmpl[d], mu[F], sd[F], coef[F], intercept.
Features (mirror infer.c exactly):
  f0 max|R|, f1 mean|R[32:]|-mean|R[:32]|, f2 mean(R[32:])-mean(R[:32]),
  f3 max|diff(R)|, f4 max|second diff(X)|, f5 std(R)   where R = X - tmpl."""
import json, struct, sys

import numpy as np

MAGIC, ITERS, LR, L2 = 0x52455331, 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, tmpl):
    R = X - tmpl
    d = X.shape[1]
    h = d // 2
    f0 = np.abs(R).max(axis=1)
    f1 = np.abs(R[:, h:]).mean(axis=1) - np.abs(R[:, :h]).mean(axis=1)
    f2 = R[:, h:].mean(axis=1) - R[:, :h].mean(axis=1)
    f3 = np.abs(np.diff(R, axis=1)).max(axis=1)
    dd = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    f4 = np.abs(dd).max(axis=1)
    f5 = R.std(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    X = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    tmpl = np.median(X, axis=0)
    F = feats(X, tmpl)
    mu, sd = F.mean(axis=0), F.std(axis=0) + 1e-9
    Z = (F - mu) / sd
    n = len(y)
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(ITERS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        w -= LR * (Z.T @ g + L2 * w)
        b -= LR * g.sum()
    out = struct.pack("<4i", MAGIC, Z.shape[1], d, 0)
    out += tmpl.astype("<f4").tobytes() + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid infer: ./infer weights.bin in.rec N  -> one byte per record, class 0/1. */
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
    long nw = 0, nx = 0, pos = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "RES1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    int F = hd[1], d = hd[2];
    long expect = 16 + 4L * ((long)d + 2L * F + F + 1);
    if (F < 1 || F > 256 || d < 3 || nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *tmpl = (const float *)(wb + 16);
    const float *mu = tmpl + d, *sd = mu + F, *coef = sd + F;
    float bias = *(const float *)(sd + 2L * F);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *R = malloc(sizeof(double) * d), *X = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos+1] << 8 | x[pos+2] << 16 | (uint32_t)x[pos+3] << 24;
        if (pos + 4 + (long)k > nx || (int)k != d) { fprintf(stderr, "bad item %ld\n", i); return 3; }
        const unsigned char *xi = x + pos + 4; pos += 4 + k;
        for (int j = 0; j < d; j++) { X[j] = (double)xi[j] / 255.0 * 8.0 - 4.0; R[j] = X[j] - tmpl[j]; }
        double f[6] = {0, 0, 0, 0, 0, 0};
        int h = d / 2;
        for (int j = 0; j < d; j++) {
            double a = fabs(R[j]);
            if (a > f[0]) f[0] = a;
            f[5] += R[j] * R[j];
            if (j < h) { f[1] -= a; f[2] -= R[j]; } else { f[1] += a; f[2] += R[j]; }
        }
        f[1] /= h; f[2] /= h; f[5] = sqrt(f[5] / d);
        for (int j = 0; j + 1 < d; j++) { double a = fabs(R[j+1] - R[j]); if (a > f[3]) f[3] = a; }
        for (int j = 0; j + 2 < d; j++) {
            double a = fabs(X[j+2] - 2.0 * X[j+1] + X[j]);
            if (a > f[4]) f[4] = a;
        }
        double s = bias;
        for (int j = 0; j < F && j < 6; j++) s += coef[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = s >= 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```