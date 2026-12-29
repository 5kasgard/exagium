```hypothesis
Family: label-featline — position-invariant shape features + linear classifier.
Anomaly types here are local, phase-random events: an injected spike makes one huge second
difference, a level shift separates the half-window means, and a frequency change alters
|first-difference| energy and zero-crossing counts. A per-position linear model (label-linear)
must waste capacity learning phase invariance; hand-built detectors expose each anomaly type
directly, so a simple standardized logistic model should separate classes with far fewer
effective parameters. Cost per item is ~77 multiply-adds, cheaper than the 64x256 table walk.
Failure mode: if anomalies are only detectable via finer interactions (e.g. spike shape vs
noise, not magnitude), dev accuracy will be at or below label-linear's; that result rejects
the hypothesis.
```
```python
"""Feature-linear family for fixed-size byte label tasks (anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window: 13 shape statistics that detect spikes (max/mean |2nd difference|),
level shifts (half-mean difference, zero-crossing balance) and frequency changes
(|1st difference| stats, half-difference contrasts), plus the raw bytes. Standardized,
then multinomial logistic regression trained with Adam (L2 1e-4, minibatch 256, 400 epochs).
weights.bin: int32 magic 0x314C4546 ("FEL1"), F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 0.05, 1e-4, 400, 256
MAGIC, NSHAPE = 0x314C4546, 13


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n, 64) uint8 -> feature matrix (n, F). Must match infer.c exactly."""
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(y, axis=1)            # j = 0..62
    d2 = np.diff(y, 2, axis=1)         # j = 0..61
    m = y.mean(1, keepdims=True)
    yc = y - m
    a1, a2 = np.abs(d1), np.abs(d2)
    prod = yc[:, :-1] * yc[:, 1:]
    zc1 = (prod[:, 0:31] < 0).sum(1).astype(np.float64)    # pairs inside first half
    zc2 = (prod[:, 32:63] < 0).sum(1).astype(np.float64)   # pairs inside second half
    shape = np.column_stack([
        a2.max(1), a2.mean(1), (d2 * d2).mean(1),
        a1.max(1), a1.mean(1), (d1 * d1).mean(1),
        m[:, 0], y.std(1), np.abs(yc).max(1),
        y[:, 32:].mean(1) - y[:, :32].mean(1),
        zc2 - zc1,
        a1[:, 32:].mean(1) - a1[:, :31].mean(1),
        a2[:, 32:].mean(1) - a2[:, :30].mean(1),
    ])
    raw = (X.astype(np.float64) - 127.5) / 127.5
    return np.concatenate([shape, raw], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = NSHAPE + d
    Fe = feats(X)
    mu = Fe.mean(0)
    sd = Fe.std(0)
    sd[sd == 0] = 1.0
    Z = (Fe - mu) / sd
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            c1t, c2t = 1 - 0.9 ** t, 1 - 0.999 ** t
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mW / c1t) / (np.sqrt(vW / c2t) + 1e-8)
            b -= LR * (mb / c1t) / (np.sqrt(vb / c2t) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Feature-linear family: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes the same 13 shape features + raw bytes as
 * train.py, standardizes, and writes the argmax class byte per record.
 * weights.bin: int32 magic 0x314C4546, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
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
    if (nw < 12 || hd[0] != 0x314C4546) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || C < 1 || C > 256 || nw != 12 + 4L * (3 * (long)F + (long)F * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double *f = malloc(sizeof(double) * (size_t)F);
    double *score = malloc(sizeof(double) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k + 13 != F) { fprintf(stderr, "item %ld is %u bytes, expected %d\n", i, k, F - 13); return 3; }
        int d = F - 13;
        double y[256];
        for (int j = 0; j < d; j++) y[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double mean = 0.0;
        for (int j = 0; j < d; j++) mean += y[j];
        mean /= d;
        double m1 = 0.0, m2 = 0.0, ad1 = 0.0, ad1h[2] = {0, 0}, ad2 = 0.0, ad2h[2] = {0, 0};
        double s2 = 0.0, s22 = 0.0, s12 = 0.0, md2 = 0.0, maxd1 = 0.0, maxd2 = 0.0, maxdev = 0.0;
        int zc[2] = {0, 0};
        double n1h = 0, n2h = 0, nd1h[2] = {0, 0}, nd2h[2] = {0, 0};
        for (int j = 0; j < d; j++) {
            double dev = y[j] - mean;
            m1 += dev * dev;
            if (dev < 0) dev = -dev;
            if (dev > maxdev) maxdev = dev;
        }
        double std = 0.0;
        for (int j = 0; j < d; j++) { double e = y[j] - mean; s2 += e * e; }
        std = s2 / d;
        for (int j = 0; j < d - 1; j++) {
            double a = y[j + 1] - y[j]; if (a < 0) a = -a;
            ad1 += a; s12 += a * a; if (a > maxd1) maxd1 = a;
            if (j >= 32) { ad1h[1] += a; n1h += 1.0; } else if (j <= 30) { ad1h[0] += a; nd1h[0] += 1.0; }
        }
        for (int j = 0; j < d - 2; j++) {
            double a = y[j + 2] - 2.0 * y[j + 1] + y[j]; if (a < 0) a = -a;
            ad2 += a; s22 += a * a; if (a > maxd2) maxd2 = a;
            if (j >= 32) { ad2h[1] += a; n2h += 1.0; } else if (j <= 29) { ad2h[0] += a; nd2h[0] += 1.0; }
        }
        for (int h = 0; h < 2; h++) {
            int s0 = h ? 32 : 0;
            for (int j = s0; j < s0 + d / 2 - 1; j++) {
                if ((y[j] - mean) * (y[j + 1] - mean) < 0.0) zc[h]++;
            }
        }
        double hm1 = 0.0, hm2 = 0.0;
        for (int j = 0; j < d / 2; j++) { hm1 += y[j]; hm2 += y[j + d / 2]; }
        m2 = hm2 / (d / 2) - hm1 / (d / 2);
        f[0] = maxd2;
        f[1] = ad2 / (d - 2);
        f[2] = s22 / (d - 2);
        f[3] = maxd1;
        f[4] = ad1 / (d - 1);
        f[5] = s12 / (d - 1);
        f[6] = mean;
        f[7] = std;
        f[8] = maxdev;
        f[9] = m2;
        f[10] = (double)(zc[1] - zc[0]);
        f[11] = ad1h[1] / n1h - ad1h[0] / nd1h[0];
        f[12] = ad2h[1] / n2h - ad2h[0] / nd2h[0];
        for (int j = 0; j < d; j++) f[13 + j] = (xi[j] - 127.5) / 127.5;
        for (int c = 0; c < C; c++) score[c] = bb[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) score[c] += z * W[(long)j * C + c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```