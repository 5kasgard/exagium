```hypothesis
Family: label-resfeat-logit — hand-crafted shape features per 64-sample window (decoded bytes), then a deterministic logistic head trained with Adam in numpy.
Why: anomalies here are local structure (single spike, level shift, frequency change), not global amplitude; features like max |second difference|, max residual from a 3-point moving average, and the best before/after mean split directly separate all three anomaly types from smooth sinusoids, far better than a linear model on raw z-scored bytes (label-linear must learn lags/derivatives implicitly through 256-way tables).
Logistic on ~9 standardized features should beat label-linear at far lower per-item cost (O(d) float ops, no 64 table lookups of W floats).
Failure mode: if sinusoid phase/noise makes these features overlap heavily between classes, dev accuracy will fall to/below the ~0.895 majority floor region of label-linear; that result would falsify the family.
Deterministic: no RNG, fixed init at zero, full-batch Adam; reproduce is byte-identical.
```

```python
"""label-resfeat-logit: shape-feature logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Features per window (decoded x = q*8/255 - 4):
  f0 max|d1|            f1 max|d2|          f2 mean|d2|
  f3 max interior curvature residual |v[i]-(v[i-1]+v[i+1])/2|
  f4 std(d1)            f5 max-min
  f6 max over splits |mean(v[:s])-mean(v[s:])|   (level shift)
  f7 mean of top-4 |d2|                                    (spike vs freq change)
  f8 max |MA8[j+8]-MA8[j]|                                 (level shift, smoothed)
Standardized by training mean/sd; logistic head, Adam, full batch, zero init.
Weights: int32 magic 0x52463131, nf, 2, 0; float32 mu[nf], inv_sd[nf], w[nf], b."""
import json, struct, sys
import numpy as np

MAGIC = 0x52463131
NF = 9
LR, EPOCHS, L2 = 0.05, 400, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):
    # v: (n, 64) float64 decoded
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    a1 = np.abs(d1)
    a2 = np.abs(d2)
    f0 = a1.max(axis=1)
    f1 = a2.max(axis=1)
    f2 = a2.mean(axis=1)
    resid = np.abs(v[:, 1:-1] - 0.5 * (v[:, :-2] + v[:, 2:]))
    f3 = resid.max(axis=1)
    f4 = d1.std(axis=1)
    f5 = v.max(axis=1) - v.min(axis=1)
    # best split mean difference
    c = np.cumsum(v, axis=1)
    tot = c[:, -1:]
    idx = np.arange(1, 64)
    left = c[:, :-1] / idx
    right = (tot - c[:, :-1]) / (64 - idx)
    f6 = np.abs(left - right).max(axis=1)
    top = np.sort(a2, axis=1)[:, -4:]
    f7 = top.mean(axis=1)
    cma = np.cumsum(np.concatenate([np.zeros((v.shape[0], 1)), v], axis=1), axis=1)
    ma8 = (cma[:, 8:] - cma[:, :-8]) / 8.0
    f8 = np.abs(np.diff(ma8, axis=1)).max(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = feats(V)
    n = F.shape[0]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = 0.0; vb = 0.0
    for t in range(1, EPOCHS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    inv = 1.0 / sd
    out = struct.pack("<4i", MAGIC, NF, 2, 0)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat-logit: ./infer weights.bin in.rec N
 * Recomputes the 9 shape features per 64-byte window, standardizes with stored mu/inv_sd,
 * scores z = w.f + b, outputs class byte (1 if z > 0). Weights size validated. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 9
#define MAGIC 0x52463131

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

static int feat64(const unsigned char *q, const float *mu, const float *inv, const float *w) {
    double v[64];
    for (int i = 0; i < 64; i++) v[i] = q[i] * 8.0 / 255.0 - 4.0;
    double f[NF] = {0};
    double d1[63], a2[62], asum = 0, amax = 0;
    for (int i = 0; i < 63; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < 62; i++) {
        double d = d1[i + 1] - d1[i];
        double a = fabs(d);
        a2[i] = a; asum += a; if (a > amax) amax = a;
    }
    f[0] = fabs(d1[0]); for (int i = 0; i < 63; i++) { double a = fabs(d1[i]); if (a > f[0]) f[0] = a; }
    f[1] = amax;
    f[2] = asum / 62.0;
    double rmax = 0;
    for (int i = 1; i < 63; i++) {
        double r = fabs(v[i] - 0.5 * (v[i - 1] + v[i + 1]));
        if (r > rmax) rmax = r;
    }
    f[3] = rmax;
    double m = 0; for (int i = 0; i < 63; i++) m += d1[i]; m /= 63.0;
    double var = 0; for (int i = 0; i < 63; i++) var += (d1[i] - m) * (d1[i] - m);
    f[4] = sqrt(var / 63.0);
    double lo = v[0], hi = v[0];
    for (int i = 1; i < 64; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
    f[5] = hi - lo;
    double c[65]; c[0] = 0;
    for (int i = 0; i < 64; i++) c[i + 1] = c[i] + v[i];
    double tot = c[64], best = 0;
    for (int s = 1; s < 64; s++) {
        double d = fabs(c[s] / s - (tot - c[s]) / (64 - s));
        if (d > best) best = d;
    }
    f[6] = best;
    double top[4] = {0, 0, 0, 0};
    for (int i = 0; i < 62; i++)
        for (int j = 0; j < 4; j++)
            if (a2[i] > top[j]) { double t = top[j]; top[j] = a2[i]; a2[i] = t; }
    f[7] = (top[0] + top[1] + top[2] + top[3]) / 4.0;
    double cma[65]; cma[0] = 0;
    for (int i = 0; i < 64; i++) cma[i + 1] = cma[i] + v[i];
    double prev = (cma[8] - cma[0]) / 8.0, mbest = 0;
    for (int j = 8; j < 56; j++) {
        double cur = (cma[j + 8] - cma[j]) / 8.0;
        double d = fabs(cur - prev);
        if (d > mbest) mbest = d;
        prev = cur;
    }
    f[8] = mbest;
    double z = 0;
    for (int i = 0; i < NF; i++) z += w[i] * ((float)f[i] - mu[i]) * inv[i];
    return z > 0.0 ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, cls, rsv;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&cls, wb + 8, 4); memcpy(&rsv, wb + 12, 4);
    if (magic != MAGIC || nf != NF || cls != 2 || nw != 16 + 4L * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *inv = mu + NF;
    const float *w = inv + NF;
    const float *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        out1 = (unsigned char)feat64(xi, mu, inv, w);
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```