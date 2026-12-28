```hypothesis
Family: label-featlog — a hand-crafted signal-feature detector plus multinomial logistic regression.
The anomalies are defined on the waveform (isolated spike, level shift, frequency change), so features that
measure exactly those phenomena (median-filter residual for spikes, split-window mean gap for level shifts,
split-window second-difference energy gap for frequency changes) should separate the classes far better than
256-way byte lookup tables, which must learn the waveform shape implicitly from raw byte identity. The model
exports only ~9 feature weights, so inference is a single linear scan over the window: far cheaper per item
than label-linear (no 64x256 table lookups) and likely more accurate. Hyperparameters (positive-class weight,
L2) are tuned on the card's tuning split (last 20% of train.in, file order), then the model is retrained on all
of train. Failure mode: if the injected anomalies are not captured by these statistics (e.g. they are defined
relative to the latent sinusoid in a way byte-level features miss), dev accuracy will fall to the majority
floor (~0.895); that outcome would falsify the hypothesis.
```

```python
"""label-featlog: hand-crafted waveform features + multinomial logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (on dequantized samples x = b*8/255 - 4): max |x - medfilt3|, max |x - medfilt5| (spikes),
|mean(half2)-mean(half1)|, |mean(last q)-mean(first q)| (level shifts), gap in mean |d2| between halves,
std(x), max|d1|, max|d2|, mean|d1| (frequency/roughness changes). Features z-scored; full-batch Adam logistic.
Class weight and L2 tuned for accuracy on the tuning split (last 20% of train.in, file order), then retrained
on all rows. weights.bin: int32 magic 0x31414645, d, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31414645
LR, ITERS = 0.05, 400
CW_GRID = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
L2_GRID = [1e-4, 1e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    xp = np.pad(x, ((0, 0), (1, 1)), mode="edge")
    m3 = np.median(np.stack([xp[:, :-2], xp[:, 1:-1], xp[:, 2:]]), axis=0)
    f1 = np.abs(xp[:, 1:-1] - m3).max(axis=1)
    xp5 = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    m5 = np.median(np.stack([xp5[:, :-4], xp5[:, 1:-3], xp5[:, 2:-2], xp5[:, 3:-1], xp5[:, 4:]]), axis=0)
    f2 = np.abs(xp5[:, 2:-2] - m5).max(axis=1)
    h = d // 2
    f3 = np.abs(x[:, h:].mean(axis=1) - x[:, :h].mean(axis=1))
    q = d // 4
    f4 = np.abs(x[:, 3 * q:].mean(axis=1) - x[:, :q].mean(axis=1))
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    h2 = d2.shape[1] // 2
    f5 = np.abs(np.abs(d2[:, h2:]).mean(axis=1) - np.abs(d2[:, :h2]).mean(axis=1))
    f6 = x.std(axis=1)
    f7 = np.abs(d1).max(axis=1)
    f8 = np.abs(d2).max(axis=1)
    f9 = np.abs(d1).mean(axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def fit(Z, y, cw, l2, C=2):
    n, k = Z.shape
    s = np.where(y == 1, cw, 1.0)
    w = np.zeros(k)
    b = np.zeros(C)
    mw = np.zeros(k); vw = np.zeros(k)
    mb = np.zeros(C); vb = np.zeros(C)
    for t in range(1, ITERS + 1):
        z = Z @ w + b
        z = z - z.max(axis=1, keepdims=True)
        P = np.exp(z)
        P /= P.sum(axis=1, keepdims=True)
        G = P
        G[np.arange(n), y] -= 1.0
        G *= s[:, None]
        gw = Z.T @ G / n + l2 * w
        gb = G.sum(axis=0) / n
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    n = len(y)
    F = feats(Xb)
    cut = n - n // 5  # tuning split: last 20% of train.in, file order
    best, bacc = None, -1.0
    for cw in CW_GRID:
        for l2 in L2_GRID:
            mu = F[:cut].mean(axis=0)
            sd = F[:cut].std(axis=0); sd[sd == 0] = 1.0
            Ztr = (F[:cut] - mu) / sd
            w, b = fit(Ztr, y[:cut], cw, l2, C)
            pred = np.argmax(F[cut:] @ w + b, axis=1)
            acc = float((pred == y[cut:]).mean())
            if acc > bacc:
                best, bacc = (cw, l2), acc
    cw, l2 = best
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w, b = fit(Z, y, cw, l2, C)
    nf = F.shape[1]
    out = struct.pack("<4i", MAGIC, Xb.shape[1], nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.reshape(nf, C).astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Recomputes the 9 waveform features per 64-byte window (see train.py), z-scores them, applies the linear
 * layer and writes the argmax class byte per record (first max wins). Format: int32 magic 0x31414645, d, nf, C;
 * float32 mu[nf], sd[nf], W[nf][C], b[C]. */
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

static double med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) b = c;
    return b;
}

static double med5(double v[5]) {
    for (int i = 0; i < 5; i++)
        for (int j = i + 1; j < 5; j++)
            if (v[j] < v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; }
    return v[2];
}

#define NF 9

static void features(const unsigned char *xb, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    double *xp = malloc(sizeof(double) * (d + 4));
    double *d1 = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *d2 = malloc(sizeof(double) * (d > 2 ? d - 2 : 1));
    for (int i = 0; i < d; i++) x[i] = xb[i] * (8.0 / 255.0) - 4.0;
    xp[0] = x[0]; xp[1] = x[0];
    for (int i = 0; i < d; i++) xp[i + 2] = x[i];
    xp[d + 2] = x[d - 1]; xp[d + 3] = x[d - 1];
    double m1 = 0;
    for (int i = 0; i < d; i++) {
        double r = fabs(xp[i + 2] - med3(xp[i], xp[i + 1], xp[i + 2]));
        if (r > m1) m1 = r;
    }
    f[0] = m1;
    double m2 = 0;
    for (int i = 0; i < d; i++) {
        double v[5] = {xp[i], xp[i + 1], xp[i + 2], xp[i + 3], xp[i + 4]};
        double r = fabs(xp[i + 2] - med5(v));
        if (r > m2) m2 = r;
    }
    f[1] = m2;
    int h = d / 2, q = d / 4;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < h; i++) s1 += x[i];
    for (int i = h; i < d; i++) s2 += x[i];
    f[2] = fabs(s2 / (d - h) - s1 / h);
    double t1 = 0, t2 = 0;
    for (int i = 0; i < q; i++) t1 += x[i];
    for (int i = 3 * q; i < d; i++) t2 += x[i];
    f[3] = fabs(t2 / (d - 3 * q) - t1 / q);
    for (int i = 0; i + 1 < d; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i + 2 < d; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    int l2 = (d - 2) / 2;
    double a1 = 0, a2 = 0;
    for (int i = 0; i < l2; i++) a1 += fabs(d2[i]);
    for (int i = l2; i + 2 < d; i++) a2 += fabs(d2[i]);
    f[4] = fabs(a2 / (d - 2 - l2) - a1 / l2);
    double mu = 0;
    for (int i = 0; i < d; i++) mu += x[i];
    mu /= d;
    double va = 0;
    for (int i = 0; i < d; i++) va += (x[i] - mu) * (x[i] - mu);
    f[5] = sqrt(va / d);
    double mx1 = 0, mx2 = 0, ad1 = 0;
    for (int i = 0; i + 1 < d; i++) {
        if (fabs(d1[i]) > mx1) mx1 = fabs(d1[i]);
        ad1 += fabs(d1[i]);
    }
    f[6] = mx1;
    for (int i = 0; i + 2 < d; i++) if (fabs(d2[i]) > mx2) mx2 = fabs(d2[i]);
    f[7] = mx2;
    f[8] = ad1 / (d - 1);
    free(x); free(xp); free(d1); free(d2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, nf, C;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x31414645 || d < 8 || nf != NF || C != 2 ||
        nw != 16L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    double sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++)
                s += W[(long)j * C + c] * (double)((f[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```