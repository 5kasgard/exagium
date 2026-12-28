```hypothesis
Family: feature-linear ("featlin") — instead of learning from raw bytes, train.py derives
physics-motivated per-window features and fits a plain softmax logistic regression on them.
Features: |first differences| and |second differences| z-scored per position (a spike at any
phase/position gives a large value at some feature), half-window means/stds/zero-crossing counts
of the signal and of |d1|, their half-to-half differences, and CUSUM-style max split statistics
on the signal (level shift anywhere in the window) and on |d1| (frequency change anywhere).
Why: anomalies here are phase-invariant local events; label-linear's per-byte tables must learn
sinusoid-phase-invariant detection from raw quantized samples, which a linear readout cannot do
well, while these rectified + split features make the three anomaly types nearly linearly
separable. Cost stays tiny: ~150 multiply-adds per item, weights ~ tens of KB.
Disconfirming result: if dev accuracy of featlin does not exceed label-linear (e.g. because the
frequency-change class needs interactions a linear readout can't express), the hypothesis fails.
```

```python
"""Feature-linear family for the anomaly task (label task, fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG)
Derives per-window features from the decoded signal (|d1|, |d2| z-scored per position,
half-window stats, CUSUM max-split stats), then fits softmax logistic regression with
Adam (lr 3e-3, L2 1e-4, batch 64, 300 epochs). Weights file: int32 magic 0x314C5446
("FTL1"), F, C, D; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def cusum(a):
    """max over split points t=1..m-1 of |mean(a[:t]) - mean(a[t:])|, per row."""
    m = a.shape[1]
    c = np.cumsum(a, axis=1)
    t = np.arange(1, m + 1)
    left = c / t
    right = (c[:, -1:] - c) / (m - t)
    return np.abs(left - right)[:, :-1].max(axis=1)


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.abs(np.diff(v, axis=1))                       # (n, 63)
    d2 = np.abs(v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2])  # (n, 62)
    h = 32
    zc = lambda s: (np.diff(np.sign(s), axis=1) != 0).sum(axis=1).astype(np.float64)
    e = [
        d1[:, :h].mean(1), d1[:, h:].mean(1),
        d2[:, :h].mean(1), d2[:, h:].mean(1),
        d1.max(1), d2.max(1),
        v[:, :h].mean(1), v[:, h:].mean(1),
        v[:, :h].std(1), v[:, h:].std(1),
        zc(v[:, :h]), zc(v[:, h:]),
    ]
    e += [e[1] - e[0], e[3] - e[2], e[7] - e[6], e[9] - e[8], e[11] - e[10]]
    e += [cusum(v), cusum(d1)]
    return np.concatenate([d1, d2, np.stack(e, axis=1)], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, n = 2, X.shape[0]
    F0 = features(X)
    mu, sd = F0.mean(0), F0.std(0)
    sd[sd < 1e-12] = 1.0
    Z = ((F0 - mu) / sd).astype(np.float32)
    F = Z.shape[1]
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    Y = np.eye(C, dtype=np.float32)[y]
    for _ in range(EPOCHS):
        order = np.random.default_rng(1).permutation(n)  # fixed seed: deterministic
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yb = Z[idx], Y[idx]
            S = zb @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            g = ((P - yb) / len(idx)).astype(np.float32)
            gW = zb.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x314C5446, F, C, 64)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-linear family for the anomaly task: ./infer weights.bin in.rec N
 * Reads 64-byte records, recomputes the feature vector, z-scores it with the stored
 * mu/sd, scores classes with W,b, writes one byte (argmax class, first max wins).
 * Weights file: int32 magic 0x314C5446, F, C, D; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 144 /* 63 + 62 + 19 */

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

static double cusum(const double *a, int m) {
    double total = 0.0, best = 0.0, c = 0.0;
    for (int i = 0; i < m; i++) total += a[i];
    for (int t = 1; t < m; t++) {
        c += a[t - 1];
        double d = fabs(c / t - (total - c) / (m - t));
        if (d > best) best = d;
    }
    return best;
}

static int zc(const double *v, int lo, int hi) {
    int c = 0;
    for (int j = lo + 1; j < hi; j++)
        if ((v[j - 1] > 0.0) != (v[j] > 0.0)) c++;
    return c;
}

static void features(const unsigned char *xb, double *f) {
    double v[D], a1[D - 1], a2[D - 2], e[19];
    for (int j = 0; j < D; j++) v[j] = xb[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < D - 1; j++) a1[j] = fabs(v[j + 1] - v[j]);
    for (int j = 0; j < D - 2; j++) a2[j] = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]);
    int h = 32, k = 0;
    for (int j = 0; j < D - 1; j++) f[k++] = a1[j];
    for (int j = 0; j < D - 2; j++) f[k++] = a2[j];
    double m1a = 0, m1b = 0, m2a = 0, m2b = 0, xa = 0, xb2 = 0;
    for (int j = 0; j < h; j++) { m1a += a1[j]; m2a += (j < D - 2) ? a2[j] : 0.0; xa += v[j]; }
    for (int j = h; j < D - 1; j++) { m1b += a1[j]; m2b += (j < D - 2) ? a2[j] : 0.0; xb2 += v[j]; }
    m1a /= h; m1b /= (D - 1 - h);
    m2a /= h; m2b /= (D - 2 - h);
    xa /= h; xb2 /= (D - h);
    double sa = 0, sb = 0;
    for (int j = 0; j < h; j++) sa += (v[j] - xa) * (v[j] - xa);
    for (int j = h; j < D; j++) sb += (v[j] - xb2) * (v[j] - xb2);
    sa = sqrt(sa / h); sb = sqrt(sb / (D - h));
    double mx1 = 0, mx2 = 0;
    for (int j = 0; j < D - 1; j++) if (a1[j] > mx1) mx1 = a1[j];
    for (int j = 0; j < D - 2; j++) if (a2[j] > mx2) mx2 = a2[j];
    int z1 = zc(v, 0, h), z2 = zc(v, h, D);
    double ex[19] = { m1a, m1b, m2a, m2b, mx1, mx2, xa, xb2, sa, sb,
                      (double)z1, (double)z2, m1b - m1a, m2b - m2a, xb2 - xa,
                      sb - sa, (double)(z2 - z1), cusum(v, D), cusum(a1, D - 1) };
    for (int j = 0; j < 19; j++) f[k++] = ex[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314C5446) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F != NF || d != D || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            for (int c = 0; c < C; c++) s[c] += (float)(z * (double)W[(long)j * C + c]);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char rec[1] = { best };
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout); fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```