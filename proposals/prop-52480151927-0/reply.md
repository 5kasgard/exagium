```hypothesis
Family: label-goertzel-resid — a structural residual detector, not a generic table learner.
Each window is decoded to doubles, projected onto a fixed bank of K=20 DFT frequencies
(Goertzel-style recurrences, no libm trig at inference). The best single bin is subtracted;
a second bin (excluding the leakage neighbourhood of the first) is subtracted too. The
12 residual/difference features (max and RMS of residual and of its first difference,
second-largest residual, max/RMS second difference of the raw signal, longest same-sign
residual run, heavy-tail fraction, RMS/max of the two-bin residual) separate the three
anomaly types: spikes give one huge residual, level shifts give a big second difference
plus a long same-sign run, frequency changes leave a large two-bin residual. A z-scored
L2 logistic on these features is trained on all of train (no RNG, so runs are
byte-identical). This should beat label-linear, which must learn the sinusoid structure
from raw bytes; a result at or below label-linear dev accuracy would falsify it. Inference
is O(K*d) ~ 1300 flops/item, far below a table dot product.
```

```python
"""label-goertzel-resid: structural residual features + logistic for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Weights: int32 magic 'GRS1', d, K, NF; float64 cw[K], sw[K], mu[NF], sd[NF], W[NF+1]."""
import json, struct, sys

import numpy as np

D, K, NF = 64, 20, 12
LR, ITERS, LAM = 1.0, 4000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def longest_run(sr):
    n, d = sr.shape
    best = np.zeros(n)
    cur = np.zeros(n)
    prev = np.full(n, -1)
    for t in range(d):
        same = sr[:, t] == prev
        cur = np.where(same, cur + 1, 1)
        best = np.maximum(best, cur)
        prev = sr[:, t]
    return best


def features(X, r, r2):
    ar = np.abs(r)
    dr = np.diff(r, axis=1)
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    m = ar.mean(axis=1, keepdims=True)
    cols = [
        ar.max(axis=1),
        ar.mean(axis=1),
        np.sqrt((r * r).mean(axis=1)),
        np.abs(dr).max(axis=1),
        np.sqrt((dr * dr).mean(axis=1)),
        np.partition(ar, -2, axis=1)[:, -2],
        np.abs(d2).max(axis=1),
        np.sqrt((d2 * d2).mean(axis=1)),
        longest_run(r > 0),
        (ar > 2.0 * m).mean(axis=1),
        np.sqrt((r2 * r2).mean(axis=1)),
        np.abs(r2).max(axis=1),
    ]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    X = (Xb.astype(np.float64) / 255.0) * 8.0 - 4.0
    n = len(X)
    t = np.arange(d)
    w = 2.0 * np.pi * np.arange(1, K + 1) / d
    cw, sw = np.cos(w), np.sin(w)
    E = np.cos(np.outer(w, t))  # K x d
    F = np.sin(np.outer(w, t))
    A = (2.0 / d) * (X @ E.T)  # n x K projection coefficients
    B = (2.0 / d) * (X @ F.T)
    P = A * A + B * B
    kb = np.argmax(P, axis=1)
    idx = np.arange(K)
    lo = np.clip(kb[:, None] - 1, 0, K - 1)
    hi = np.clip(kb[:, None] + 1, 0, K - 1)
    P2 = np.where((idx[None, :] >= lo) & (idx[None, :] <= hi), -1.0, P)
    kb2 = np.argmax(P2, axis=1)
    rows = np.arange(n)
    r = X - (A[rows, kb, None] * E[kb] + B[rows, kb, None] * F[kb])
    r2 = r - (A[rows, kb2, None] * E[kb2] + B[rows, kb2, None] * F[kb2])
    G = features(X, r, r2)
    mu = G.mean(axis=0)
    sd = G.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (G - mu) / sd
    npos = y.sum()
    swt = np.where(y == 1, 1.0, max(n - npos, 1.0) / max(npos, 1.0))
    W = np.zeros(NF + 1)
    for _ in range(ITERS):
        z = Z @ W[:NF] + W[NF]
        p = 1.0 / (1.0 + np.exp(-z))
        e = swt * (p - y)
        gw = (e @ Z) / swt.sum() + LAM * W[:NF]
        gb = e.sum() / swt.sum()
        W[:NF] -= LR * gw
        W[NF] -= LR * gb
    out = struct.pack("<4siii", b"GRS1", d, K, NF)
    out += np.concatenate([cw, sw, mu, sd, W]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-goertzel-resid: ./infer weights.bin in.rec N
 * Recomputes the training features with the same recurrences and applies the stored
 * logistic. Weights: magic 'GRS1', d, K, NF; doubles cw[K], sw[K], mu[NF], sd[NF], W[NF+1]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "GRS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t K = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t NF = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (d < 1 || d > 4096 || K < 1 || K > 256 || NF < 1 || NF > 256 ||
        nw != 16 + 8L * (2L * K + 3L * (NF + 1))) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *cw = (const double *)(wb + 16), *swd = cw + K;
    const double *mu = swd + K, *sd = mu + NF, *W = sd + NF; /* W has NF+1 entries */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * d), *P = malloc(sizeof(double) * K);
    double *ab = malloc(sizeof(double) * K), *bb = malloc(sizeof(double) * K);
    double *e1 = malloc(sizeof(double) * d), *f1 = malloc(sizeof(double) * d);
    double *e2 = malloc(sizeof(double) * d), *f2 = malloc(sizeof(double) * d);
    double *r = malloc(sizeof(double) * d), *r2 = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int t = 0; t < d; t++) xs[t] = (double)xi[t] / 255.0 * 8.0 - 4.0;
        for (int kk = 0; kk < K; kk++) {
            double e = 1.0, f = 0.0, se = 0.0, sb = 0.0;
            for (int t = 0; t < d; t++) {
                se += xs[t] * e; sb += xs[t] * f;
                double ne = e * cw[kk] - f * swd[kk];
                f = f * cw[kk] + e * swd[kk]; e = ne;
            }
            double a = 2.0 / d * se, b = 2.0 / d * sb;
            ab[kk] = a; bb[kk] = b; P[kk] = a * a + b * b;
        }
        int best = 0;
        for (int kk = 1; kk < K; kk++) if (P[kk] > P[best]) best = kk;
        int lo = best - 1 < 0 ? 0 : best - 1, hi = best + 1 > K - 1 ? K - 1 : best + 1;
        int b2 = -1; double p2 = -1.0;
        for (int kk = 0; kk < K; kk++)
            if ((kk < lo || kk > hi) && P[kk] > p2) { p2 = P[kk]; b2 = kk; }
        if (b2 < 0) b2 = best;
        double e = 1.0, f = 0.0, e3 = 1.0, f3 = 0.0;
        for (int t = 0; t < d; t++) {
            e1[t] = e; f1[t] = f; e2[t] = e3; f2[t] = f3;
            double ne = e * cw[best] - f * swd[best];
            f = f * cw[best] + e * swd[best]; e = ne;
            ne = e3 * cw[b2] - f3 * swd[b2];
            f3 = f3 * cw[b2] + e3 * swd[b2]; e3 = ne;
        }
        double arm = 0.0, srr = 0.0;
        for (int t = 0; t < d; t++) {
            r[t] = xs[t] - ab[best] * e1[t] - bb[best] * f1[t];
            r2[t] = r[t] - ab[b2] * e2[t] - bb[b2] * f2[t];
            arm += (r[t] > 0 ? r[t] : -r[t]);
            srr += r[t] * r[t];
        }
        arm /= d;
        double G[16];
        double m1 = -1.0, m2 = -1.0, drmax = 0.0, drr = 0.0, d2max = 0.0, d2r = 0.0;
        double cnt = 0.0, s2 = 0.0, r2max = 0.0;
        for (int t = 0; t < d; t++) {
            double a = r[t] > 0 ? r[t] : -r[t];
            if (a > m1) { m2 = m1; m1 = a; } else if (a > m2) m2 = a;
            if (a > 2.0 * arm) cnt += 1.0;
            s2 += r2[t] * r2[t];
            if (r2[t] > r2max) r2max = r2[t]; if (-r2[t] > r2max) r2max = -r2[t];
        }
        for (int t = 1; t < d; t++) {
            double dv = r[t] - r[t - 1], adv = dv > 0 ? dv : -dv;
            if (adv > drmax) drmax = adv; drr += dv * dv;
        }
        for (int t = 1; t + 1 < d; t++) {
            double dv = xs[t + 1] - 2.0 * xs[t] + xs[t - 1], adv = dv > 0 ? dv : -dv;
            if (adv > d2max) d2max = adv; d2r += dv * dv;
        }
        double br = 0.0, cur = 0.0; int ps = -1;
        for (int t = 0; t < d; t++) {
            int s = r[t] > 0 ? 1 : 0;
            cur = (s == ps) ? cur + 1.0 : 1.0;
            if (cur > br) br = cur;
            ps = s;
        }
        if (NF > 12) { fprintf(stderr, "bad NF\n"); return 3; }
        double gv[12] = { m1, arm, srr / d, drmax, drr / (d - 1), m2,
                          d2max, d2r / (d - 2), br, cnt / d, s2 / d, r2max };
        G[0] = 0.0;
        for (int t = 0; t < d; t++) G[0] += (r[t] > 0 ? r[t] : -r[t]); /* unused placeholder */
        double s = W[NF];
        for (int j = 0; j < NF; j++) {
            double sdv = sd[j] > 0 ? sd[j] : 1.0;
            s += W[j] * ((gv[j] - mu[j]) / sdv);
        }
        unsigned char out = s > 0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```