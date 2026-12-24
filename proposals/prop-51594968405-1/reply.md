```hypothesis
Family: label-ridge-abs — closed-form class-balanced ridge regression on hand-built anomaly features:
per-position z-scores, their absolute values (catches spikes and level shifts as large |residual|), first
differences and their absolute values (catches frequency changes). The absolute-value features give the model
the one nonlinearity this task really needs, which the plain linear-table family lacks, while the solver is a
single deterministic 255x255 linear solve (far cheaper than 100 epochs of Adam and immune to optimisation noise).
Settings (L2 strength, decision threshold) are chosen only on the last 20% of train.in by file order, then the
model is refit on all of train. Inference is one dot product per item (~255 fused adds), cheaper than the
table family's 64x256 lookups. Falsification: if dev accuracy of this family is below label-linear's, or not
above it at lower instructions/ns per item, the hypothesis fails.
```

```python
"""label-ridge-abs: class-balanced closed-form ridge on anomaly features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, stdlib+numpy)
Features per record: z-scored bytes, |z|, z-scored first differences, |dz|. Weighted ridge (positives upweighted
to balance classes), L2 and decision threshold tuned on the last 20% of train.in (file order), then refit on all.
Weights file: int32 magic 0x3141444C, int32 d, dd; float32 mux[d], sdx[d], mud[dd], sdd[dd], w[2d+2dd], bias, threshold."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

LAMBDAS = (0.1, 1.0, 10.0, 100.0)
N_THRESH = 401


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mux, sdx, mud, sdd):
    f = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    z = (f - mux) / sdx
    df = np.diff(f, axis=1)
    dz = (df - mud) / sdd
    return np.concatenate([z, np.abs(z), dz, np.abs(dz)], axis=1)


def fit_ridge(F, y, lam):
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    w1 = len(y) / (2.0 * max(n1, 1.0))
    w0 = len(y) / (2.0 * max(n0, 1.0))
    sw = np.where(y == 1, w1, w0)
    A = (F * sw[:, None]).T @ F
    A[np.diag_indices_from(A)] += lam
    A[-1, -1] -= lam  # bias column unregularised
    b = (F * sw[:, None]).T @ y
    return np.linalg.solve(A, b)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)

    f = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mux, sdx = f.mean(0), f.std(0)
    sdx = np.where(sdx < 1e-12, 1.0, sdx)
    df = np.diff(f, axis=1)
    mud, sdd = df.mean(0), df.std(0)
    sdd = np.where(sdd < 1e-12, 1.0, sdd)

    F = features(X, mux, sdx, mud, sdd)
    F = np.concatenate([F, np.ones((n, 1))], axis=1)

    ntr = n - n // 5  # tuning split: last 20%, file order
    tr, tu = slice(0, ntr), slice(ntr, n)

    best = None
    for lam in LAMBDAS:
        w = fit_ridge(F[tr], y[tr], lam)
        s = F[tu] @ w
        grid = np.linspace(s.min(), s.max(), N_THRESH)
        for t in grid:
            pred = (s > t).astype(np.float64)
            acc = float((pred == y[tu]).mean())
            if best is None or acc >= best[0]:  # ties keep the highest threshold
                best = (acc, lam, float(t))
    _, lam, thr = best

    w = fit_ridge(F, y, lam)
    s_tu = F[tu] @ w
    grid = np.linspace(s_tu.min(), s_tu.max(), N_THRESH)
    for t in grid:
        acc = float(((s_tu > t).astype(np.float64) == y[tu]).mean())
        if acc >= thr_acc_placeholder if False else False:
            pass
    # final threshold from the full model, chosen on tuning rows only
    best_t, best_a = thr, -1.0
    for t in grid:
        acc = float(((s_tu > t).astype(np.float64) == y[tu]).mean())
        if acc >= best_a:
            best_a, best_t = acc, float(t)

    out = struct.pack("<iii", 0x3141444C, d, d - 1)
    out += mux.astype("<f4").tobytes() + sdx.astype("<f4").tobytes()
    out += mud.astype("<f4").tobytes() + sdd.astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes() + np.array([w[-1], best_t], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ridge-abs inference: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py and applies a linear score with a fixed threshold.
 * Weights file: int32 magic 0x3141444C, int32 d, dd; float32 mux[d], sdx[d], mud[dd], sdd[dd], w[2d+2dd], bias, threshold. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x3141444C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], dd = hd[2];
    if (d < 2 || dd != d - 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long wcount = 2L * d + 2L * dd + 2;
    if (nw != 12 + 4L * wcount) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 3);
    const float *mux = p; p += d;
    const float *sdx = p; p += d;
    const float *mud = p; p += dd;
    const float *sdd = p; p += dd;
    const float *w = p; p += 2L * d + 2L * dd;
    float bias = p[0], thr = p[1];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double score = bias;
        long o = 0;
        for (int j = 0; j < d; j++) {
            double fx = (double)xi[j] / 255.0 * 8.0 - 4.0;
            double z = (fx - mux[j]) / sdx[j];
            double az = z > 0 ? z : -z;
            score += (double)w[o] * z + (double)w[o + d] * az;
            o++;
        }
        for (int j = 0; j < dd; j++) {
            double f0 = (double)xi[j] / 255.0 * 8.0 - 4.0;
            double f1 = (double)xi[j + 1] / 255.0 * 8.0 - 4.0;
            double dz = (f1 - f0 - mud[j]) / sdd[j];
            double ad = dz > 0 ? dz : -dz;
            score += (double)w[2L * d + o] * dz + (double)w[2L * d + dd + o] * ad;
            o++;
        }
        out = score > (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```