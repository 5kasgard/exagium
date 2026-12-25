```hypothesis
Family: label-handfeat — a hand-crafted feature classifier for anomaly windows.
Instead of raw bytes alone, train a class-balanced logistic model on engineered features that
directly expose the three injected anomaly types: per-byte z-scores (catches spikes),
first differences and their absolute values (catches frequency changes), and global scalars
(mean, std, half-window mean shift, diff energy, max |z|; catches level shifts).
A linear model on these features is much better matched to the anomaly generative process
than a linear model on raw bytes (label-linear), because spikes/shifts/frequency changes are
linearly separable in this feature space, while raw-byte logistic must learn temporal structure
from scratch. Inference is ~195 multiply-adds per item, far cheaper than any table of 64*256 rows.
Falsification: if dev accuracy of label-handfeat is <= label-linear's dev accuracy, the
engineered features do not capture the injected anomalies better than raw bytes and the
family should be dropped.
```
```python
"""label-handfeat: class-balanced logistic regression on hand-crafted anomaly features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window: per-byte z-scores (d), standardized first differences (d-1),
standardized |diff| (d-1), and ng global scalars (mean, std, half-mean shift, diff std, max|z|).
Weights file: int32 magic 0x46545231, d, ng, nf, C; float32 mu[d], sd[d], dm, ds, am, as,
gm[ng], gs[ng], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 0.05, 1e-4, 400, 128
SCALE = 8.0 / 255.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0); sd[sd == 0] = 1.0
    z = (X - mu) / sd
    d = np.diff(X, axis=1)
    dm = d.mean(); ds = d.std() or 1.0
    zd = (d - dm) / ds
    ad = np.abs(zd)
    am = ad.mean(); asd = ad.std() or 1.0
    fa = (ad - am) / asd
    g = np.stack([X.mean(1), X.std(1),
                  X[:, X.shape[1] // 2:].mean(1) - X[:, :X.shape[1] // 2].mean(1),
                  d.std(1), np.abs(z).max(1)], axis=1)
    gm = g.mean(0); gs = g.std(0); gs[gs == 0] = 1.0
    F = np.concatenate([z, zd, fa, (g - gm) / gs], axis=1)
    stats = (mu, sd, dm, ds, am, asd, gm, gs)
    return F.astype(np.float64), stats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = (X - 127.5) * SCALE
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F, (mu, sd, dm, ds, am, asd, gm, gs) = features(X)
    nf = F.shape[1]
    # class-balanced loss weights (deterministic)
    n1 = max(int((y == 1).sum()), 1)
    w = np.where(y == 1, (n - n1) / float(n1), 1.0)
    wsum = w.sum()
    rng = np.random.default_rng(SEED)
    Wt = np.zeros((nf, C)); b = np.zeros(C)
    mW = np.zeros_like(Wt); vW = np.zeros_like(Wt); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yb, wb = F[idx], y[idx], w[idx]
            S = zb @ Wt + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            P *= wb[:, None]
            gW = zb.T @ P / wsum + L2 * Wt
            gb = P.sum(0) / wsum
            t += 1
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            Wt -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", 0x46545231, d, len(gm), nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += struct.pack("<4f", dm, ds, am, asd)
    out += gm.astype("<f4").tobytes() + gs.astype("<f4").tobytes()
    out += Wt.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-handfeat infer: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted features per record and applies a linear classifier.
 * Format: see train.py. Output: one byte per record (argmax class, first max wins). */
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
    if (nw < 20 || hd[0] != 0x46545231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], ng = hd[2], nf = hd[3], C = hd[4];
    if (d < 2 || ng < 1 || nf < 1 || C < 1 || C > 256 ||
        nw != 20L + 4L * (2L * d + 4 + 2L * ng + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *sd = mu + d;
    const float *sc = sd + d;           /* dm, ds, am, as */
    const float *gm = sc + 4, *gs = gm + ng;
    const float *W = gs + ng, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *zd = malloc(sizeof(float) * (d - 1));
    float *fa = malloc(sizeof(float) * (d - 1));
    float *g = malloc(sizeof(float) * ng);
    float *F = malloc(sizeof(float) * nf);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            double v = ((double)xi[j] - 127.5) * (8.0 / 255.0);
            z[j] = (float)(((double)v - mu[j]) / sd[j]);
        }
        for (int j = 0; j < d - 1; j++)
            zd[j] = (float)(((double)xi[j + 1] - (double)xi[j]) * (8.0 / 255.0) - sc[0]) / sc[1];
        for (int j = 0; j < d - 1; j++)
            fa[j] = (float)((fabs(zd[j]) - sc[2]) / sc[3]);
        double m = 0, v = 0, hd2 = 0, dstd = 0, mz = 0;
        int half = d / 2;
        for (int j = 0; j < d; j++) m += xi[j];
        m = m / d * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < d; j++) {
            double w = ((double)xi[j] - 127.5) * (8.0 / 255.0);
            v += (w - m) * (w - m);
            if (fabs(z[j]) > mz) mz = fabs(z[j]);
        }
        v /= d;
        for (int j = 0; j < d - 1; j++) {
            double dd = ((double)xi[j + 1] - (double)xi[j]) * (8.0 / 255.0);
            dstd += dd * dd;
        }
        dstd = dstd / (d - 1);
        for (int j = half; j < d; j++) hd2 += xi[j];
        for (int j = 0; j < half; j++) hd2 -= xi[j];
        hd2 = hd2 / (d - half) * (8.0 / 255.0);
        g[0] = (float)m; g[1] = (float)v; g[2] = (float)hd2; g[3] = (float)dstd; g[4] = (float)mz;
        for (int j = 0; j < ng; j++) g[j] = (float)(((double)g[j] - gm[j]) / gs[j]);
        int o = 0;
        for (int j = 0; j < d; j++) F[o++] = z[j];
        for (int j = 0; j < d - 1; j++) F[o++] = zd[j];
        for (int j = 0; j < d - 1; j++) F[o++] = fa[j];
        for (int j = 0; j < ng; j++) F[o++] = g[j];
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < nf; j++) {
            float f = F[j];
            for (int c = 0; c < C; c++) s[c] += f * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```