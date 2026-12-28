```hypothesis
Family: feat-mlp-lite — a small hand-crafted-feature MLP for anomaly windows.
Instead of raw bytes, train.py extracts 25 interpretable temporal features per 64-sample
window (top-3 |residual after 5-tap moving average| for spikes, max/mean |first difference|,
half-mean and best-split mean shift for level shifts, per-quarter diff energy and mean|r|
plus zero-crossing counts for frequency changes, quarter means). Features are z-scored and
fed to one ReLU layer (H=24) trained with Adam; weights.bin stores mu/sd/W1/b1/W2/b2 and
infer.c recomputes the identical features in C (~25 cheap passes over 64 bytes) then a
25x24x2 MLP — a few thousand instructions per item, far below feat-mlp's 493k.
Prior front shows feature models dominate here (0.9805 @ 10088, 0.9860 @ 493k); the
anomaly types map directly onto these statistics, so a compact MLP on them should reach
>=0.98 dev accuracy at <15k instr/item. If it lands below ~0.975 or well above the
featmlp cost point, the feature set is missing the discriminative structure and fails.
```

```python
"""feat-mlp-lite: hand-crafted temporal features + one-hidden-layer MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (25): top-3 |residual| after 5-tap moving average, mean|max residual|, max/min residual,
max/mean |first difference|, half-mean shift, best-split mean shift (value, position/64),
per-quarter diff energy, per-quarter mean|residual|, per-quarter mean, zero crossings per half.
Weights: int32 magic 0x41464D31, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

MAGIC = 0x41464D31
H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n = X.shape[0]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    p = np.empty((n, 68))
    p[:, 0] = p[:, 1] = v[:, 0]
    p[:, 2:66] = v
    p[:, 66] = p[:, 67] = v[:, 63]
    S = np.zeros((n, 69))
    S[:, 1:] = np.cumsum(p, axis=1)
    m = (S[:, 5:] - S[:, :-5]) / 5.0
    r = v - m
    ar = np.abs(r)
    top = np.sort(ar, axis=1)[:, ::-1][:, :3]
    d = np.diff(v, axis=1)
    ad = np.abs(d)
    d2 = np.zeros((n, 64))
    d2[:, :63] = d * d
    qd = d2.reshape(n, 4, 16).sum(axis=2)
    qmr = ar.reshape(n, 4, 16).mean(axis=2)
    qm = v.reshape(n, 4, 16).mean(axis=2)
    half = v[:, 32:].mean(axis=1) - v[:, :32].mean(axis=1)
    cs = np.cumsum(v, axis=1)
    tot = cs[:, 63:64]
    idx = np.arange(8, 57)
    head = cs[:, idx - 1]
    val = np.abs((tot - head) / (64 - idx) - head / idx)
    bi = val.argmax(axis=1)
    f_best = val[np.arange(n), bi]
    f_pos = (bi + 8) / 64.0
    gmean = v.mean(axis=1, keepdims=True)
    t = (v > gmean).astype(np.int8)
    ch = (t[:, 1:] != t[:, :-1])
    zc0 = ch[:, :31].sum(axis=1).astype(np.float64)
    zc1 = ch[:, 32:63].sum(axis=1).astype(np.float64)
    return np.column_stack([top, ar.mean(axis=1), r.max(axis=1), r.min(axis=1),
                            ad.max(axis=1), ad.mean(axis=1), half, f_best, f_pos,
                            qd, qmr, qm, zc0, zc1])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X[:1]).shape[1]
    Z = features(X)
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P / len(yy)

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p_, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p_ -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    for arr in [mu, sd, W1.reshape(-1), b1, W2.reshape(-1), b2]:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp-lite: ./infer weights.bin in.rec N
 * Recomputes the 25 temporal features (same formulas as train.py) per 64-byte record,
 * z-scores them, runs one ReLU layer, outputs argmax class (first max wins).
 * Format: int32 magic 0x41464D31, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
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

static double v[64], pv[68], res[64], dv[63];

static void features(const unsigned char *b, double *f) {
    for (int i = 0; i < 64; i++) v[i] = b[i] * (8.0 / 255.0) - 4.0;
    pv[0] = pv[1] = v[0];
    for (int i = 0; i < 64; i++) pv[2 + i] = v[i];
    pv[66] = pv[67] = v[63];
    double sum[25] = {0};
    for (int i = 0; i < 64; i++) {
        double m = (pv[i] + pv[i + 1] + pv[i + 2] + pv[i + 3] + pv[i + 4]) / 5.0;
        res[i] = v[i] - m;
    }
    double a[64];
    for (int i = 0; i < 64; i++) a[i] = res[i] < 0 ? -res[i] : res[i];
    for (int k = 0; k < 3; k++) {
        int bi = 0;
        for (int i = 1; i < 64; i++) if (a[i] > a[bi]) bi = i;
        f[k] = a[bi]; a[bi] = -1.0;
    }
    double am = 0, rmax = res[0], rmin = res[0];
    for (int i = 0; i < 64; i++) {
        am += a[i] < 0 ? -a[i] - 1e-300 : a[i]; /* a was mutated for top-3; recompute */
        if (res[i] > rmax) rmax = res[i];
        if (res[i] < rmin) rmin = res[i];
    }
    am = 0;
    for (int i = 0; i < 64; i++) { double x = res[i] < 0 ? -res[i] : res[i]; am += x; }
    f[3] = am / 64.0; f[4] = rmax; f[5] = rmin;
    double dmax = 0, dam = 0;
    for (int i = 0; i < 63; i++) {
        dv[i] = v[i + 1] - v[i];
        double x = dv[i] < 0 ? -dv[i] : dv[i];
        if (x > dmax) dmax = x;
        dam += x;
    }
    f[6] = dmax; f[7] = dam / 63.0;
    double sh = 0, sh2 = 0;
    for (int i = 0; i < 32; i++) { sh += v[i]; sh2 += v[32 + i]; }
    f[8] = sh2 / 32.0 - sh / 32.0;
    double cs[64], tot = 0;
    cs[0] = v[0];
    for (int i = 1; i < 64; i++) cs[i] = cs[i - 1] + v[i];
    tot = cs[63];
    double bestv = -1; int bestp = 8;
    for (int s = 8; s <= 56; s++) {
        double head = cs[s - 1];
        double val = (tot - head) / (64 - s) - head / s;
        if (val < 0) val = -val;
        if (val > bestv) { bestv = val; bestp = s; }
    }
    f[9] = bestv; f[10] = bestp / 64.0;
    for (int q = 0; q < 4; q++) { f[11 + q] = 0; f[15 + q] = 0; f[19 + q] = 0; }
    for (int i = 0; i < 63; i++) {
        int q = i / 16; if (q > 3) q = 3;
        f[11 + q] += dv[i] * dv[i];
    }
    for (int i = 0; i < 64; i++) {
        int q = i / 16;
        double x = res[i] < 0 ? -res[i] : res[i];
        f[15 + q] += x;
        f[19 + q] += v[i];
    }
    for (int q = 0; q < 4; q++) { f[15 + q] /= 16.0; f[19 + q] /= 16.0; }
    double gmean = tot / 64.0;
    int zc0 = 0, zc1 = 0;
    for (int i = 1; i < 64; i++) {
        if (i == 31 || i == 32 || i == 63) continue;
        int t0 = v[i - 1] > gmean, t1 = v[i] > gmean;
        if (t0 != t1) { if (i < 32) zc0++; else zc1++; }
    }
    f[23] = (double)zc0; f[24] = (double)zc1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], Hh = hd[2], C = hd[3];
    if (F != 25 || Hh < 1 || Hh > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (F + F + (long)F * Hh + Hh + (long)Hh * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F), *z = malloc(sizeof(double) * F);
    double *h = malloc(sizeof(double) * Hh), *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - mu[j]) / sd[j];
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += z[j] * W1[(long)j * Hh + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < Hh; u++) a += h[u] * W2[(long)u * C + c];
            s[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```