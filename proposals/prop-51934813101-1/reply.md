```hypothesis
Family: label-residlog — a residual-feature logistic model. Train computes the per-position mean/sd of the byte windows
(mostly normal sinusoids), converts each window to a z-scored residual r, and reduces it to 8 physically-motivated
scalar features (max positive/negative residual, mean residual, mean |r|, late-minus-early mean = level shift,
second-difference energy = frequency change, first-difference energy, count of |r|>3 = spike). A deterministic
full-batch logistic regression on these standardized features is trained; all thresholds live in the weights file.
Why: all three injected anomaly types map to one of these features (spike→max/count, shift→F4, frequency change→F5/F6),
so a 1-layer model on them should beat a generic 64×256×2 linear table, while inference costs ~O(d) double ops per
item — orders of magnitude cheaper than the table lookup family. Failure mode: if anomalies are only detectable via
subtle joint patterns the 8 features miss, dev accuracy will fall at or below the label-linear baseline; that result
would falsify the family.
```

```python
"""Residual-feature logistic family for anomaly windows (label tasks, fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Per-position z-score residual r = (x - mean) / sd from training windows, reduced to F scalar anomaly features;
full-batch logistic regression (lr LR, ITERS steps, no randomness). Weights format:
int32 magic 0x31524541, d, F, C; float32 mean[d], sd[d], fmu[F], fsd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31524541
LR, ITERS = 0.5, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def featurize(R):
    d = R.shape[1]
    h = d // 2
    d1 = np.diff(R, axis=1)
    d2 = R[:, 2:] - 2.0 * R[:, 1:-1] + R[:, :-2]
    return np.stack([
        R.max(axis=1),
        -R.min(axis=1),
        R.mean(axis=1),
        np.abs(R).mean(axis=1),
        R[:, h:].mean(axis=1) - R[:, :h].mean(axis=1),
        (d2 * d2).mean(axis=1),
        (d1 * d1).mean(axis=1),
        (np.abs(R) > 3.0).sum(axis=1).astype(np.float64),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    R = (X - mu) / sd
    Z = featurize(R)
    F = Z.shape[1]
    fmu = Z.mean(axis=0)
    fsd = Z.std(axis=0)
    fsd[fsd < 1e-12] = 1.0
    Zs = (Z - fmu) / fsd
    n = len(y)
    # full-batch logistic regression, class 1 score = w.z + b
    w = np.zeros(F)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Zs @ w + b)))
        gw = Zs.T @ (p - y) / n
        gb = (p - y).mean()
        w -= LR * gw
        b -= LR * gb
    W = np.stack([-w, w])          # class 0 score fixed at 0 via bias below
    bb = np.array([-b, 0.0])       # so argmax(-w.z-b, 0) == argmax(w.z+b)
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-feature logistic anomaly detector: ./infer weights.bin in.rec N
 * Reads N records of d bytes; outputs one byte per record: 1 if the residual-feature
 * logistic score exceeds 0. Weights format: see train.py. libc/libm only, C11. */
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
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x31524541 || d < 2 || F < 1 || C != 2 ||
        nw != (long)(16 + 4 * (2L * d + 2L * F + (long)C * F + C))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *fmu = sd + d;
    const float *fsd = fmu + F;
    const float *W = fsd + F;          /* C x F */
    const float *bb = W + (long)C * F; /* C */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *r = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * F);
    if (!r || !f) { fprintf(stderr, "oom\n"); return 3; }
    int h = d / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double sum = 0, asum = 0, late = 0, early = 0, e1 = 0, e2 = 0;
        double mx = -1e300, mn = 1e300;
        int cnt = 0;
        for (int j = 0; j < d; j++) {
            r[j] = ((double)xi[j] - mu[j]) / sd[j];
            if (r[j] > mx) mx = r[j];
            if (r[j] < mn) mn = r[j];
            sum += r[j]; asum += fabs(r[j]);
            if (fabs(r[j]) > 3.0) cnt++;
            if (j >= h) late += r[j]; else early += r[j];
            if (j > 0) { double dd = r[j] - r[j - 1]; e1 += dd * dd; }
            if (j > 1) {
                double dd = r[j] - 2.0 * r[j - 1] + r[j - 2];
                e2 += dd * dd;
            }
        }
        f[0] = mx;
        f[1] = -mn;
        f[2] = sum / d;
        f[3] = asum / d;
        f[4] = late / (d - h) - early / h;
        f[5] = e2 / (d - 2);
        f[6] = e1 / (d - 1);
        f[7] = (double)cnt;
        double s1 = 0.0; /* class 1 score: w.z + b, i.e. -(score stored for class 0) */
        for (int j = 0; j < F; j++) {
            double z = (f[j] - fmu[j]) / fsd[j];
            s1 += (double)W[F + j] * z;
        }
        s1 += bb[1];
        double s0 = 0.0;
        for (int j = 0; j < F; j++) {
            double z = (f[j] - fmu[j]) / fsd[j];
            s0 += (double)W[j] * z;
        }
        s0 += bb[0];
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```