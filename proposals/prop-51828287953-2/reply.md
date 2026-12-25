```hypothesis
Family: label-lda-delta — a Gaussian generative classifier (shared-covariance LDA) on hand-built temporal
features: raw samples, first differences, and second differences. First differences make a +-(8 sd) spike an
extreme value, a +6 sd level shift a persistent offset of dx, and a frequency change a change in |dx|/d2x
magnitude, so the anomaly class becomes nearly linearly separable from the noisy sinusoid class — much more
so than for the raw bytes that label-linear sees. Training is closed-form (class means + pooled covariance
with shrinkage), fully deterministic, and fast; because the shared covariance cancels, the decision rule is
a single linear functional, so inference is one dot product over 189 features per item — cheaper per item
than label-linear's 64 table lookups over 256-wide rows. Failure mode: if the dev accuracy does not exceed
the label-linear table model (or the majority floor of ~0.895), the feature/ generative assumption is wrong
and this family should be dropped.
```

```python
"""label-lda-delta: shared-covariance LDA on temporal features (samples, d/dt, d2/dt2).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per record of d bytes: x (d), dx (d-1), d2x (d-2) -> F = 3d-2 float64 features.
Fit class means mu_c and pooled covariance S; shrink S' = S + lam*tr(S)/F*I; decision is the standard
shared-covariance LDA linear functional w = S'^-1 (mu1 - mu0), b = log(p1/p0) - 0.5(mu1-mu0)'S'^-1(mu1+mu0).
Weights file: int32 magic 0x4C444131 ("LDA1"), int32 F, then float32 w[F], float32 b."""
import json, struct, sys

import numpy as np

MAGIC = 0x4C444131
LAM = 0.1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    dx = np.diff(x, axis=1)
    d2 = np.diff(dx, axis=1)
    return np.concatenate([x, dx, d2], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    if C != 2:
        raise SystemExit("label-lda-delta supports 2 classes")
    Z = feats(X)
    n, F = Z.shape
    mus = np.zeros((2, F))
    cov = np.zeros((F, F))
    ns = np.zeros(2)
    for c in range(2):
        Zc = Z[y == c]
        ns[c] = len(Zc)
        mus[c] = Zc.mean(axis=0)
        dc = Zc - mus[c]
        cov += dc.T @ dc
    cov /= max(n - 2, 1)
    cov += LAM * (np.trace(cov) / F) * np.eye(F)
    Sinv = np.linalg.inv(cov)
    diff = mus[1] - mus[0]
    w = Sinv @ diff
    b = np.log(ns[1] / ns[0]) - 0.5 * diff @ (Sinv @ (mus[1] + mus[0]))
    # sanity: training accuracy
    pred = (Z @ w + b) > 0
    acc = float((pred == y).mean())
    sys.stderr.write("train acc %.4f  rate %.4f\n" % (acc, y.mean()))
    out = struct.pack("<2i", MAGIC, F)
    out += np.concatenate([w.astype(np.float32), np.array([b], np.float32)]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lda-delta: shared-covariance LDA on temporal features. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x4C444131, int32 F, then F+1 float32 (w[F], b). Each input record is d bytes;
 * output is one byte: 1 if w.f(x)+b > 0 else 0, where f = [x, diff(x), diff(diff(x))]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x4C444131 || F < 3 || nw != 8 + 4L * (F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w = (const float *)(wb + 8);
    float b;
    memcpy(&b, wb + 8 + 4L * F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[MAXD * 3];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 3 || k > MAXD) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        int d = (int)k;
        for (int j = 0; j < d; j++) f[j] = (float)xi[j];
        for (int j = 0; j + 1 < d; j++) f[d + j] = (float)xi[j + 1] - (float)xi[j];
        for (int j = 0; j + 2 < d; j++) f[d + (d - 1) + j] = f[d + j + 1] - f[d + j];
        double s = (double)b;
        for (int j = 0; j < F; j++) s += (double)f[j] * (double)w[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```