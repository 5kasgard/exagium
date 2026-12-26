```hypothesis
Family: label-anofeat — a hand-crafted feature extractor for 64-sample anomaly windows plus a small
logistic head (weights: per-feature mean/scale + logistic W,b). The card says anomalies are an injected
spike, level shift, or frequency change on a noisy sinusoid; raw per-byte linear models must learn these
from lookup tables, while decoded-sample features (second differences, moving-average residuals, first-
vs-second-half mean and energy shifts, local peak-to-peak) point directly at all three anomaly types.
Expect dev accuracy above label-linear; if dev accuracy is <= label-linear's, the residual features are not
separating the anomaly types and the family should be dropped. Inference is ~13 features over 64 bytes,
so ns/item should also be well below any per-byte-table model.
```
```python
"""label-anofeat: hand-crafted anomaly features + logistic head for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features are computed on decoded samples y = b*8/255 - 4 (inverse of (x+4)/8*255):
global mean/sd, |first-difference| mean, max |second difference|, mean/max |residual vs moving avg 5|,
first-vs-second-half mean shift of y and of residual, residual-energy half shift, max 8-window p2p.
Weights: int32 magic 0x314F4E41, nf, C; float32 mu[nf], inv[nf], W[nf*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, W_POS = 1, 0.05, 1e-4, 400, 2.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.atleast_2d(X)
    y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = y.shape
    pad = np.pad(y, ((0, 0), (2, 2)), mode="edge")
    sm = np.zeros_like(y)
    for k in range(5):
        sm += pad[:, k:k + d]
    r = y - sm / 5.0
    d1 = np.abs(np.diff(y, axis=1))
    d2 = np.abs(y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2])
    h = d // 2
    mu = y.mean(axis=1)
    sd = y.std(axis=1) + 1e-9
    p2p = np.empty(n)
    for i in range(n):
        w = np.lib.stride_tricks.sliding_window_view(y[i], 8)
        p2p[i] = (w.max(axis=1) - w.min(axis=1)).max()
    F = np.column_stack([
        mu, sd,
        d1.mean(axis=1),
        d2.max(axis=1),
        np.sqrt((r * r).mean(axis=1)),
        np.abs(r).max(axis=1),
        np.abs(r).mean(axis=1),
        np.abs(r[:, :h].mean(axis=1) - r[:, h:].mean(axis=1)),
        np.abs(mu - y[:, h:].mean(axis=1)),
        np.abs((r[:, :h] ** 2).mean(axis=1) - (r[:, h:] ** 2).mean(axis=1)),
        p2p,
        d2.max(axis=1) / sd,
        np.abs(r).max(axis=1) / sd,
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0) + 1e-9
    Z = (F - mu) / sd
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C)); b = np.zeros(C)
    m = [np.zeros_like(W), np.zeros_like(b)]
    v = [np.zeros_like(W), np.zeros_like(b)]
    wpos = np.where(y == 1, W_POS, 1.0)
    sw = wpos.sum()
    t = 0
    for _ in range(EPOCHS):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        P *= wpos[:, None] / sw
        gW = Z.T @ P + L2 * W
        gb = P.sum(axis=0)
        t += 1
        for i, g in enumerate([gW, gb]):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            g = (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if i == 0:
                W -= LR * g
            else:
                b -= LR * g
    out = struct.pack("<3i", 0x314F4E41, k, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N — one output byte (argmax class) per 64-byte record.
 * Weights: int32 magic 0x314F4E41, nf, C; float32 mu[nf], invsd[nf], W[nf*C], b[C].
 * Features must mirror train.py exactly (decoded y = b*8/255 - 4, double math). */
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

#define D 64
#define NF 13

static void features(const unsigned char *x, double *F) {
    double y[D], r[D], sm;
    double mu = 0, m2 = 0, ad1 = 0, md2 = 0, sr2 = 0, mr = 0, mar = 0;
    double rh1 = 0, rh2 = 0, yh2 = 0, e1 = 0, e2 = 0, maxr = 0, p2p = 0, md2s, mrs;
    for (int i = 0; i < D; i++) { y[i] = x[i] * 8.0 / 255.0 - 4.0; mu += y[i]; }
    mu /= D;
    for (int i = 0; i < D; i++) m2 += (y[i] - mu) * (y[i] - mu);
    double sd = sqrt(m2 / D) + 1e-9;
    for (int i = 0; i < D; i++) {
        sm = 0;
        for (int k = -2; k <= 2; k++) {
            int j = i + k; if (j < 0) j = 0; if (j >= D) j = D - 1;
            sm += y[j];
        }
        r[i] = y[i] - sm / 5.0;
        double a = fabs(r[i]); mar += a; sr2 += r[i] * r[i]; if (a > maxr) maxr = a;
        if (i > 0) ad1 += fabs(y[i] - y[i - 1]);
        if (i > 1) { double d2 = fabs(y[i] - 2 * y[i - 1] + y[i - 2]); if (d2 > md2) md2 = d2; }
        if (i < D / 2) { rh1 += r[i]; e1 += r[i] * r[i]; } else { rh2 += r[i]; e2 += r[i] * r[i]; yh2 += y[i]; }
    }
    for (int i = 0; i + 8 <= D; i++) {
        double mn = y[i], mx = y[i];
        for (int j = i + 1; j < i + 8; j++) { if (y[j] < mn) mn = y[j]; if (y[j] > mx) mx = y[j]; }
        if (mx - mn > p2p) p2p = mx - mn;
    }
    F[0] = mu;
    F[1] = sd;
    F[2] = ad1 / (D - 1);
    F[3] = md2;
    F[4] = sqrt(sr2 / D);
    F[5] = maxr;
    F[6] = mar / D;
    F[7] = fabs(rh1 / (D / 2) - rh2 / (D - D / 2));
    F[8] = fabs(mu - yh2 / (D - D / 2));
    F[9] = fabs(e1 / (D / 2) - e2 / (D - D / 2));
    F[10] = p2p;
    F[11] = md2 / sd;
    F[12] = maxr / sd;
    (void)mr; (void)mrs; (void)md2s;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x314F4E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != NF || C != 2 || nw != 12 + 4L * (2 * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + nf, *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF], s[2];
    unsigned char best = 0, out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        for (int c = 0; c < C; c++) {
            double a = b[c];
            for (int j = 0; j < NF; j++) a += ((F[j] - (double)mu[j]) / (double)sd[j]) * W[(long)j * C + c];
            s[c] = a;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        out = best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```