```hypothesis
Family: label-resid — a handcrafted signal-feature detector: each 64-sample window is decoded to floats and reduced to 12 interpretable anomaly features (max/σ of second differences for spikes, CUSUM and half/quarter mean shifts for level shifts, and half/quarter comparisons of std, lag-1 autocorrelation, zero-crossing rate and total variation for frequency changes), then a multinomial logistic head is trained on the z-scored features. Anomalies here are localized structural events, so per-byte linear models must waste capacity learning shift-invariance; the features capture each injection type directly, so this should beat label-linear at far lower per-item cost (O(d) arithmetic, 12 weights per class vs 64×256 tables). If dev accuracy does not exceed label-linear (or clearly match it with lower ns/item), the feature set is missing what distinguishes the classes and the family fails.
```

```python
"""label-resid: handcrafted temporal-feature anomaly detector with a logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are computed on y = byte*(8/255)-4 per 64-sample window: second-difference max/std (spikes),
CUSUM max and mean shifts (level shifts), and split/quarter comparisons of std, lag-1 autocorrelation,
zero-crossing rate and total variation (frequency changes). Z-scored, then softmax regression (Adam,
full batch). Weights: int32 magic 0x52455331, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Y):
    # Y: (n, d) float64 decoded samples
    n, d = Y.shape
    F = []
    d1 = np.diff(Y, axis=1)                                   # (n, d-1)
    d2 = Y[:, 2:] - 0.5 * (Y[:, 1:-1] + Y[:, :-1])            # second difference
    F.append(np.abs(d2).max(axis=1))
    F.append(d2.std(axis=1))
    F.append(np.abs(d1).max(axis=1))
    mu = Y.mean(axis=1, keepdims=True)
    cs = np.cumsum(Y - mu, axis=1)
    t = np.arange(1, d + 1)[None, :]
    F.append(np.abs(cs[:, :-1] / t[:, :-1]).max(axis=1))      # CUSUM running-mean deviation
    h = d // 2
    F.append(np.abs(Y[:, :h].mean(1) - Y[:, h:].mean(1)))
    s1, s2 = Y[:, :h].std(1), Y[:, h:].std(1)
    F.append(np.abs(np.log((s1 + 1e-3) / (s2 + 1e-3))))
    def lag1(A):
        A = A - A.mean(1, keepdims=True)
        return (A[:, :-1] * A[:, 1:]).mean(1) / (A[:, :].std(1) ** 2 + 1e-9)
    F.append(np.abs(lag1(Y[:, :h]) - lag1(Y[:, h:])))
    def zc(A):
        return ((A[:, 1:] * A[:, :-1]) < 0).mean(1)
    F.append(np.abs(zc(Y[:, :h]) - zc(Y[:, h:])))
    F.append(np.abs((Y - mu) / (Y.std(1, keepdims=True) + 1e-9)).max(1))
    q = d // 4
    qm = np.stack([Y[:, i * q:(i + 1) * q].mean(1) for i in range(4)], 1)
    qs = np.stack([Y[:, i * q:(i + 1) * q].std(1) for i in range(4)], 1)
    F.append(np.abs(np.diff(qm, axis=1)).max(1))
    F.append(np.abs(np.log((qs[:, :-1] + 1e-3) / (qs[:, 1:] + 1e-3))).max(1))
    qtv = np.stack([np.abs(np.diff(Y[:, i * q:(i + 1) * q], axis=1)).mean(1) for i in range(4)], 1)
    F.append(np.abs(np.log((qtv[:, :-1] + 1e-3) / (qtv[:, 1:] + 1e-3))).max(1))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    Z = feats(Y)
    Fd = Z.shape[1]
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = (Z - mu) / sd
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W = np.zeros((Fd, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Yoh = np.zeros((n, C)); Yoh[np.arange(n), y] = 1.0
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Yoh) / n
        gW = Z.T @ G + L2 * W; gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x52455331, Fd, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").T.tobytes() + b.astype("<f4").tobytes()  # W stored [C][F]
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads weights (magic 0x52455331, int32 F, C, pad; float32 mu[F], sd[F], W[C][F], b[C]),
 * recomputes the same 12 temporal features per 64-sample window, scores classes, argmax (first wins). */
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

#define MAXD 4096
static double y[MAXD], dm1[MAXD], dm2[MAXD], cs[MAXD], qm[8], qs[8], qtv[8];

static void features(const unsigned char *xb, int d, double *F) {
    double s = 0.0;
    for (int i = 0; i < d; i++) { y[i] = xb[i] * (8.0 / 255.0) - 4.0; s += y[i]; }
    double mu = s / d;
    cs[0] = y[0] - mu;
    for (int i = 1; i < d; i++) cs[i] = cs[i - 1] + y[i] - mu;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double e = y[i] - mu; var += e * e; }
    double sd = sqrt(var / d);
    double m2 = 0, s2 = 0, m1m = 0;
    for (int i = 0; i < d - 1; i++) { dm1[i] = y[i + 1] - y[i]; double a = fabs(dm1[i]); if (a > m1m) m1m = a; }
    for (int i = 0; i < d - 2; i++) {
        dm2[i] = y[i + 2] - 0.5 * (y[i + 1] + y[i]);
        double a = fabs(dm2[i]); if (a > m2) m2 = a;
        s2 += dm2[i] * dm2[i];
    }
    double cusum = 0;
    for (int i = 0; i < d - 1; i++) { double a = fabs(cs[i] / (i + 1)); if (a > cusum) cusum = a; }
    int h = d / 2, q = d / 4;
    double mhl = 0, mhr = 0, shl = 0, shr = 0;
    for (int i = 0; i < h; i++) { mhl += y[i]; shl += (y[i] - mhl / (i + 1)) * (y[i] - mhl / (i + 1)); }
    mhl /= h;
    shl = 0; for (int i = 0; i < h; i++) { double e = y[i] - mhl; shl += e * e; }
    shl = sqrt(shl / h);
    for (int i = h; i < d; i++) mhr += y[i];
    mhr /= (d - h);
    shr = 0; for (int i = h; i < d; i++) { double e = y[i] - mhr; shr += e * e; }
    shr = sqrt(shr / (d - h));
    double l1l = 0, l1r = 0;
    { double m = 0; for (int i = 0; i < h; i++) m += y[i]; m /= h;
      double num = 0, den = 0;
      for (int i = 0; i < h; i++) { double e = y[i] - m; den += e * e; if (i + 1 < h) num += e * (y[i + 1] - m); }
      l1l = num / (den + 1e-9); }
    { double m = 0; for (int i = h; i < d; i++) m += y[i]; m /= (d - h);
      double num = 0, den = 0;
      for (int i = h; i < d; i++) { double e = y[i] - m; den += e * e; if (i + 1 < d) num += e * (y[i + 1] - m); }
      l1r = num / (den + 1e-9); }
    double zcl = 0, zcr = 0;
    for (int i = 0; i + 1 < h; i++) if (y[i] * y[i + 1] < 0) zcl += 1;
    for (int i = h; i + 1 < d; i++) if (y[i] * y[i + 1] < 0) zcr += 1;
    zcl /= (h > 1 ? h - 1 : 1); zcr /= (d - h > 1 ? d - h - 1 : 1);
    double mz = fabs((sd > 1e-9 ? (fabs(y[0] - mu) / sd) : 0.0));
    for (int i = 1; i < d; i++) { double a = sd > 1e-9 ? fabs(y[i] - mu) / sd : 0.0; if (a > mz) mz = a; }
    for (int k = 0; k < 4; k++) {
        double m = 0, v = 0, tv = 0;
        for (int i = k * q; i < (k + 1) * q; i++) m += y[i];
        m /= q;
        for (int i = k * q; i < (k + 1) * q; i++) { double e = y[i] - m; v += e * e; }
        v = sqrt(v / q);
        for (int i = k * q; i + 1 < (k + 1) * q; i++) tv += fabs(y[i + 1] - y[i]);
        tv /= (q > 1 ? q - 1 : 1);
        qm[k] = m; qs[k] = v; qtv[k] = tv;
    }
    double dqm = 0, dqs = 0, dqtv = 0;
    for (int k = 0; k < 3; k++) {
        double a = fabs(qm[k + 1] - qm[k]); if (a > dqm) dqm = a;
        a = fabs(log((qs[k] + 1e-3) / (qs[k + 1] + 1e-3))); if (a > dqs) dqs = a;
        a = fabs(log((qtv[k] + 1e-3) / (qtv[k + 1] + 1e-3))); if (a > dqtv) dqtv = a;
    }
    F[0] = m2; F[1] = sqrt(s2 / (d - 2 > 0 ? d - 2 : 1)); F[2] = m1m; F[3] = cusum;
    F[4] = fabs(mhl - mhr); F[5] = fabs(log((shl + 1e-3) / (shr + 1e-3)));
    F[6] = fabs(l1l - l1r); F[7] = fabs(zcl - zcr); F[8] = mz;
    F[9] = dqm; F[10] = dqs; F[11] = dqtv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "RES1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F != 12 || C < 1 || C > 256 ||
        nw != 16L + 4L * (F + F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + F, *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[12]; double sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8 || k > MAXD) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        features(xi, (int)k, fv);
        int best = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += ((fv[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)c * F + j];
            sc[c] = s;
            if (c > 0 && sc[c] > sc[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```