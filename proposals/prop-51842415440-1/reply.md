```hypothesis
Family: template-residual anomaly features + logistic head ("label-tfeatures"). Instead of learning per-byte table weights, fit a per-position mean/std template of the "normal" window from training data, then score each window with 5 interpretable residual features: max |z| (spike), mean of top-3 |z| (robust spike), first-half vs second-half mean difference (level shift), max |mean over sliding 8-sample blocks| (shift anywhere), and the L1 distance between the normalized 32-point periodograms of the two 16-sample halves (frequency change). A small L2-regularized logistic regression on these features (trained full-batch Adam, zero init, fully deterministic) should separate the three injected anomaly types from noisy sinusoids far better than a linear model on raw bytes, because the features are matched to the card's documented anomaly mechanisms; it should also be cheaper per item (a few hundred flops). A negative result: if dev accuracy of this family is <= the label-linear baseline (or below majority 0.895+), the feature set does not capture the injected anomalies and the family fails.
```

```python
"""Template-residual feature family for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Fit per-position mean/std of the (mostly normal) training windows, z-score each window against the
template, compute 5 hand-crafted features matched to the card's anomaly types (spike, level shift,
frequency change), and train an L2 logistic regression on them with full-batch Adam.
Weights format: int32 magic 0x46545231, d, F, C; float32 mu[d], sd[d], fmu[F], fsd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, F = 0x46545231, 5
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V, mu, sd):
    # V: (n, d) dequantized values; returns (n, F) features
    z = (V - mu) / sd
    az = np.abs(z)
    n, d = V.shape
    out = np.empty((n, F))
    out[:, 0] = az.max(axis=1)
    top = az.copy()
    acc = np.zeros(n)
    for _ in range(3):
        j = top.argmax(axis=1)
        acc += top[np.arange(n), j]
        top[np.arange(n), j] = -1e30
    out[:, 1] = acc / 3.0
    out[:, 2] = np.abs(z[:, d // 2:].mean(axis=1) - z[:, :d // 2].mean(axis=1))
    # max |mean over sliding blocks of 8|
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), z], axis=1), axis=1)
    bm = np.abs((c[:, 8:] - c[:, :-8]) / 8.0).max(axis=1)
    out[:, 3] = bm
    # spectral change between halves: normalized 32-point periodograms, L1 distance
    k = np.arange(1, 16)
    ang = 2 * np.pi * k[:, None] * np.arange(32)[None, :] / 32.0
    cs, sn = np.cos(ang), np.sin(ang)
    spec = np.empty((n, 2, 15))
    for h in range(2):
        seg = V[:, h * 32:(h + 1) * 32]
        c0 = seg - seg.mean(axis=1, keepdims=True)
        re = c0 @ cs.T
        im = -(c0 @ sn.T)
        p = re * re + im * im
        spec[:, h] = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-30)
    out[:, 4] = 0.5 * np.abs(spec[:, 0] - spec[:, 1]).sum(axis=1)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mu = V.mean(axis=0)
    sd = V.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Fx = feats(V, mu, sd)
    fmu = Fx.mean(axis=0)
    fsd = Fx.std(axis=0)
    fsd[fsd < 1e-12] = 1.0
    Zf = (Fx - fmu) / fsd
    n = len(y)
    # balanced logistic regression, full-batch Adam, zero init (deterministic)
    wpos = n / (2.0 * max((y == 1).sum(), 1))
    wneg = n / (2.0 * max((y == 0).sum(), 1))
    wgt = np.where(y == 1, wpos, wneg)
    W = np.zeros((C, F))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Yk = y.astype(np.int64)
    for t in range(1, ITERS + 1):
        s = Zf @ W.T + b
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(n), Yk] -= 1.0
        p *= wgt[:, None]
        p /= n
        gW = p.T @ Zf + L2 * W
        gb = p.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Template-residual feature classifier: ./infer weights.bin in.rec N
 * Reads int32 magic 0x46545231, d, F, C; float32 mu[d], sd[d], fmu[F], fsd[F], W[C][F], b[C].
 * Per record: dequantize bytes, z-score vs template, compute F features, argmax class (first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, F, C;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x46545231 || d < 1 || d > 65536 || F < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + 2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + d, *fmu = sd + d, *fsd = fmu + F;
    const float *W = fsd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d), *z = malloc(sizeof(double) * d);
    double *fz = malloc(sizeof(double) * F), *sc = malloc(sizeof(double) * C);
    int H = d / 2, K = H - 1; /* periodogram bins 1..H-1 */
    double *p1 = malloc(sizeof(double) * (K > 0 ? K : 1)), *p2 = malloc(sizeof(double) * (K > 0 ? K : 1));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            v[j] = xi[j] * (8.0 / 255.0) - 4.0;
            double s = sd[j] < 1e-6f ? 1.0 : sd[j];
            z[j] = (v[j] - mu[j]) / s;
        }
        /* f0: max |z| */
        double m = 0.0;
        for (int j = 0; j < d; j++) if (fabs(z[j]) > m) m = fabs(z[j]);
        fz[0] = m;
        /* f1: mean of top-3 |z| */
        double t1 = -1e300, t2 = -1e300, t3 = -1e300;
        for (int j = 0; j < d; j++) {
            double a = fabs(z[j]);
            if (a > t1) { t3 = t2; t2 = t1; t1 = a; }
            else if (a > t2) { t3 = t2; t2 = a; }
            else if (a > t3) t3 = a;
        }
        fz[1] = (t1 + t2 + t3) / 3.0;
        /* f2: |mean second half - mean first half| of z */
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < H; j++) s1 += z[j];
        for (int j = H; j < d; j++) s2 += z[j];
        fz[2] = fabs(s2 / H - s1 / H);
        /* f3: max |mean over sliding block of 8| */
        double bm = 0.0;
        for (int w0 = 0; w0 + 8 <= d; w0++) {
            double s = 0.0;
            for (int j = w0; j < w0 + 8; j++) s += z[j];
            if (fabs(s / 8.0) > bm) bm = fabs(s / 8.0);
        }
        fz[3] = bm;
        /* f4: L1 distance between normalized periodograms of the two halves */
        double tot1 = 0.0, tot2 = 0.0;
        for (int h = 0; h < 2; h++) {
            double base = 0.0, cs[64];
            for (int j = 0; j < H; j++) { cs[j] = v[h * H + j]; base += cs[j]; }
            base /= H;
            for (int kk = 0; kk < K; kk++) {
                double re = 0.0, im = 0.0;
                for (int j = 0; j < H; j++) {
                    double ang = 2.0 * M_PI * (kk + 1) * j / H;
                    re += (cs[j] - base) * cos(ang);
                    im -= (cs[j] - base) * sin(ang);
                }
                double p = re * re + im * im;
                if (h == 0) { p1[kk] = p; tot1 += p; }
                else { p2[kk] = p; tot2 += p; }
            }
        }
        double dl1 = 0.0;
        if (tot1 < 1e-30) tot1 = 1e-30;
        if (tot2 < 1e-30) tot2 = 1e-30;
        for (int kk = 0; kk < K; kk++) dl1 += fabs(p1[kk] / tot1 - p2[kk] / tot2);
        fz[4] = 0.5 * dl1;
        /* standardize and score */
        for (int j = 0; j < F; j++) {
            double s = fsd[j] < 1e-12f ? 1.0 : fsd[j];
            fz[j] = (fz[j] - fmu[j]) / s;
        }
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += W[(long)c * F + j] * fz[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```