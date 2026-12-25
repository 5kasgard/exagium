```hypothesis
Family: label-resid-feats — hand-crafted residual/spectral features per 64-byte window (scaled bytes, first and second differences, Laplacian deviations from the local sinusoid, per-block means/variances, global spread), folded-standardized, fed to a multinomial logistic classifier trained with weighted Adam in numpy.
Why: injected anomalies (spike, level shift, frequency change) are pointwise/derivative events; first/second differences and local-residual maxima expose them directly, whereas label-linear must learn them from raw lookup tables. All features are computed with the same IEEE double operations in numpy and C (sums, diffs, means — no transcendentals), so train/infer agree bit-for-bit on the argmax except in exact ties.
Cheap: 204 features, one dot product per item — far below a 64x256 table scan per class; inference should be under the label-linear ns/item while accuracy should exceed it (a large positive margin over the 0.9 majority floor). If dev accuracy does not beat the label-linear-style baseline's ~0.9x level, or misclassifies frequency-change windows in particular, the feature set is wrong and the family fails.
No tuning split is used: hyperparameters are fixed (seed 1, lr 5e-2, 40 epochs, L2 1e-4, pos weight 2).
```

```python
"""label-resid-feats: hand-crafted residual features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (all computed in exact IEEE double in both train.py and infer.c):
  64 scaled bytes, 63 scaled first diffs, 62 scaled second diffs, 62 scaled |Laplacian residuals|,
  global: mean, variance, max|byte-127.5|/64, max|d1|/64, max|d2|/64, mean|lap|/64, max|lap|/64,
  4x16 blocks: mean and variance of each block.  F = 204.
Weights file: int32 magic 0x46545231 ('FTR1'), d=64, F, C=2; float32 W[F][C], b[C] (folded standardization)."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH, POSW = 1, 5e-2, 1e-4, 40, 64, 2.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)                    # (n, 64) exact integer-valued doubles
    d1 = x[:, 1:] - x[:, :-1]
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    lap = x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) / 2.0
    sd = 64.0
    mean = x.sum(axis=1, keepdims=True) / 64.0
    var = ((x - mean) ** 2).sum(axis=1, keepdims=True) / 64.0
    blocks = x.reshape(-1, 4, 16)
    bmean = blocks.sum(axis=2, keepdims=True).reshape(-1, 4, 1) / 16.0
    bmean = np.repeat(bmean, 16, axis=2).reshape(-1, 4) if False else blocks.sum(axis=2) / 16.0
    bvar = ((blocks - bmean[:, :, None]) ** 2).sum(axis=2) / 16.0
    glob = np.concatenate([
        mean, var,
        (np.abs(x - 127.5).max(axis=1, keepdims=True)) / sd,
        (np.abs(d1).max(axis=1, keepdims=True)) / sd,
        (np.abs(d2).max(axis=1, keepdims=True)) / sd,
        (np.abs(lap).mean(axis=1, keepdims=True)) / sd,
        (np.abs(lap).max(axis=1, keepdims=True)) / sd,
    ], axis=1)
    return np.concatenate([
        (x - 127.5) / sd, d1 / sd, d2 / sd, np.abs(lap) / sd, glob, bmean, bvar
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    Z = features(X)
    F = Z.shape[1]
    mu, v = Z.mean(axis=0), Z.var(axis=0)
    sdv = np.sqrt(v)
    sdv[sdv < 1e-12] = 1.0
    Zs = (Z - mu) / sdv
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    sw = np.where(y == 1, POSW, 1.0)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Zs[idx], y[idx], sw[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None] / ww.sum()
            gW = z.T @ P + L2 * W
            gb = P.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # fold standardization: logit = (W/sd)·z + (b - (W*mu)/sd)
    Wf = W / sdv[:, None]
    bf = b - (W * (mu / sdv)[:, None]).sum(axis=0)
    out = struct.pack("<4i", 0x46545231, d, F, C)
    out += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid-feats inference: ./infer weights.bin in.rec N
 * Recomputes the same double-precision features as train.py for each 64-byte record,
 * then applies logistic regression; outputs one byte (argmax class, first max wins).
 * Weights: int32 magic 0x46545231, d=64, F, C; float32 W[F][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 204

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

static double fabs_(double v) { return v < 0.0 ? -v : v; }

static void compute_features(const unsigned char *xi, double *Z) {
    double x[D], d1[D - 1], d2[D - 2], lap[D - 2], amean, var, sum = 0.0;
    int i, f = 0;
    for (i = 0; i < D; i++) { x[i] = (double)xi[i]; sum += x[i]; }
    for (i = 0; i < D - 1; i++) d1[i] = x[i + 1] - x[i];
    for (i = 0; i < D - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    for (i = 0; i < D - 2; i++) lap[i] = x[i + 1] - (x[i] + x[i + 2]) / 2.0;
    amean = sum / 64.0;
    double ss = 0.0;
    for (i = 0; i < D; i++) { double e = x[i] - amean; ss += e * e; }
    var = ss / 64.0;
    double mx = 0.0, md1 = 0.0, md2 = 0.0, mla = 0.0, sla = 0.0;
    for (i = 0; i < D; i++) { double a = fabs_(x[i] - 127.5); if (a > mx) mx = a; }
    for (i = 0; i < D - 1; i++) { double a = fabs_(d1[i]); if (a > md1) md1 = a; }
    for (i = 0; i < D - 2; i++) { double a = fabs_(d2[i]); if (a > md2) md2 = a; }
    for (i = 0; i < D - 2; i++) { double a = fabs_(lap[i]); sla += a; if (a > mla) mla = a; }
    for (i = 0; i < D; i++) Z[f++] = (x[i] - 127.5) / 64.0;
    for (i = 0; i < D - 1; i++) Z[f++] = d1[i] / 64.0;
    for (i = 0; i < D - 2; i++) Z[f++] = d2[i] / 64.0;
    for (i = 0; i < D - 2; i++) Z[f++] = fabs_(lap[i]) / 64.0;
    Z[f++] = amean;
    Z[f++] = var;
    Z[f++] = mx / 64.0;
    Z[f++] = md1 / 64.0;
    Z[f++] = md2 / 64.0;
    Z[f++] = sla / 62.0 / 64.0;
    Z[f++] = mla / 64.0;
    for (int bl = 0; bl < 4; bl++) {
        double s = 0.0, bm, bv = 0.0;
        for (i = 0; i < 16; i++) s += x[bl * 16 + i];
        bm = s / 16.0;
        for (i = 0; i < 16; i++) { double e = x[bl * 16 + i] - bm; bv += e * e; }
        Z[f++] = bm;
        Z[f++] = bv / 16.0;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, Fh, C;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&Fh, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x46545231 || d != D || Fh != F || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 4L * (long)F * C + 4L * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 16);
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double Z[F], sc[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *xi = x + pos + 4;
        pos += 4 + k;
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi, Z);
        int bc = 0;
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int j = 0; j < F; j++) s += Z[j] * (double)W[(long)j * C + c];
            sc[c] = s;
            if (c > 0 && s > sc[bc]) bc = c;
        }
        best = (unsigned char)bc;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```