```hypothesis
Family: featstat-log — robust handcrafted anomaly statistics + standardized logistic regression.
Each 64-sample window is decoded to doubles and reduced to 14 deterministic features: spike stats vs a running median (max/min/max-abs/mean-abs/std of residuals), level shifts (second half minus first half, quarter shifts), frequency-change proxies (mean |first difference| and |second difference| split by halves and their differences, zero crossings), plus global std and range. A logistic model is trained with Adam; the class-1 bias offset is tuned for accuracy on the tuning split (last 20% of train.in), then weights are trained on all of train.
Why it should do well: the three anomaly types (spike ±8 sd, level shift, frequency change) are almost linearly separable in these features, so a linear head should approach the ~0.98 front (anofeat/sigfeat) at far lower cost: inference is one median filter plus ~14 arithmetic aggregates per item, no matrix work.
Falsified if: dev accuracy stays near the 0.905 majority floor or below label-linear, meaning the features do not separate the anomaly types.
```

```python
"""featstat-log: handcrafted anomaly statistics + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights format: int32 magic 0x53544131, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x53544131
F_DIM, C = 14, 2
SEED, EPOCHS, LR, BATCH = 1, 120, 3e-3, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n = V.shape[0]
    F = np.empty((n, F_DIM))
    for i in range(n):
        v = V[i]
        med = np.empty(64)
        for j in range(64):
            lo, hi = max(0, j - 4), min(64, j + 5)
            med[j] = np.median(v[lo:hi])
        r = v - med
        d = np.diff(v)
        ad = np.abs(d)
        d2 = np.diff(d)
        ad2 = np.abs(d2)
        vm = v.mean()
        zc = int(np.sum((v[:-1] - vm) * (v[1:] - vm) < 0))
        F[i] = [r.max(), r.min(), np.abs(r).max(), np.abs(r).mean(), r.std(),
                v[32:].mean() - v[:32].mean(), v[40:56].mean() - v[24:40].mean(),
                ad[:32].mean(), ad[32:].mean(), ad2[:31].mean(), ad2[31:].mean(),
                zc, v.std(), v.max() - v.min()]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = features(V)
    n = len(y)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F_DIM, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g, g.sum(0)]
            t += 1
            for pi, gr in enumerate(grads):
                p = (W, b)[pi]
                m, v = state[pi]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Tune the class-1 bias offset on the tuning split (last 20% of train.in, file order),
    # using the float32-rounded parameters exactly as infer.c will see them.
    mu32, sd32 = mu.astype(np.float32), sd.astype(np.float32)
    W32, b32 = W.astype(np.float32), b.astype(np.float32)
    Zall = ((F - mu32.astype(np.float64)) / sd32.astype(np.float64)).astype(np.float32)
    Sc = Zall @ W32 + b32
    m = int(n * 0.8)
    st, sy = Sc[m:], y[m:]
    best_acc, best_delta = -1.0, 0.0
    for delta in np.arange(-3.0, 3.0001, 0.05):
        pred = (st[:, 1] + np.float32(delta) > st[:, 0]).astype(np.int64)
        acc = float((pred == sy).mean())
        if acc > best_acc + 1e-12:
            best_acc, best_delta = acc, float(delta)
    b32[1] += np.float32(best_delta)
    out = (struct.pack("<4i", MAGIC, F_DIM, C, 0)
           + mu32.astype("<f4").tobytes() + sd32.astype("<f4").tobytes()
           + W32.astype("<f4").tobytes() + b32.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featstat-log: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes the same 14 features as train.py, scores with a
 * 2-class logistic head, writes one output byte (class index) per record.
 * Weights format: int32 magic 0x53544131, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C]. */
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

static double v[64], med[64], r[64], fv[14];

static void compute(const unsigned char *xi) {
    double vm = 0.0, mx = -1e30, mn = 1e30, ss = 0.0;
    for (int j = 0; j < 64; j++) {
        v[j] = xi[j] * 8.0 / 255.0 - 4.0;
        vm += v[j];
        if (v[j] > mx) mx = v[j];
        if (v[j] < mn) mn = v[j];
    }
    vm /= 64.0;
    for (int j = 0; j < 64; j++) {
        int lo = j - 4 < 0 ? 0 : j - 4, hi = j + 5 > 64 ? 64 : j + 5, L = hi - lo;
        double tmp[9];
        for (int q = 0; q < L; q++) tmp[q] = v[lo + q];
        for (int a = 1; a < L; a++) {           /* insertion sort, deterministic */
            double key = tmp[a]; int b = a - 1;
            while (b >= 0 && tmp[b] > key) { tmp[b + 1] = tmp[b]; b--; }
            tmp[b + 1] = key;
        }
        med[j] = tmp[L / 2];
    }
    double rmx = -1e30, rmn = 1e30, ramax = 0.0, rasum = 0.0, rssum = 0.0;
    for (int j = 0; j < 64; j++) {
        r[j] = v[j] - med[j];
        double ar = r[j] < 0 ? -r[j] : r[j];
        if (r[j] > rmx) rmx = r[j];
        if (r[j] < rmn) rmn = r[j];
        if (ar > ramax) ramax = ar;
        rasum += ar; rssum += r[j] * r[j];
    }
    double rstd = 0.0;
    double rmu = 0.0;
    for (int j = 0; j < 64; j++) rmu += r[j];
    rmu /= 64.0;
    for (int j = 0; j < 64; j++) { double e = r[j] - rmu; rstd += e * e; }
    rstd = rstd / 64.0; rstd = rstd > 0 ? rstd : 0.0;
    /* sqrt via Newton on rsqrt-free loop: use libc sqrt is fine (libm allowed) */
    extern double sqrt(double);
    rstd = sqrt(rstd);
    double h1 = 0.0, h2 = 0.0, q3 = 0.0, q4 = 0.0;
    for (int j = 0; j < 32; j++) h1 += v[j];
    for (int j = 32; j < 64; j++) h2 += v[j];
    for (int j = 24; j < 40; j++) q3 += v[j];
    for (int j = 40; j < 56; j++) q4 += v[j];
    h1 /= 32.0; h2 /= 32.0; q3 /= 16.0; q4 /= 16.0;
    double ad1a = 0.0, ad1b = 0.0, ad2a = 0.0, ad2b = 0.0;
    for (int j = 0; j < 32; j++) { double d = v[j + 1] - v[j]; ad1a += d < 0 ? -d : d; }
    for (int j = 32; j < 63; j++) { double d = v[j + 1] - v[j]; ad1b += d < 0 ? -d : d; }
    for (int j = 0; j < 31; j++) {
        double d1 = v[j + 1] - v[j], d2 = v[j + 2] - v[j + 1], dd = d2 - d1;
        ad2a += dd < 0 ? -dd : dd;
    }
    for (int j = 31; j < 62; j++) {
        double d1 = v[j + 1] - v[j], d2 = v[j + 2] - v[j + 1], dd = d2 - d1;
        ad2b += dd < 0 ? -dd : dd;
    }
    int zc = 0;
    for (int j = 0; j < 63; j++) if ((v[j] - vm) * (v[j + 1] - vm) < 0.0) zc++;
    for (int j = 0; j < 64; j++) { double e = v[j] - vm; ss += e * e; }
    ss = ss / 64.0; ss = ss > 0 ? ss : 0.0;
    double vstd = sqrt(ss);
    fv[0] = rmx; fv[1] = rmn; fv[2] = ramax; fv[3] = rasum / 64.0; fv[4] = rstd;
    fv[5] = h2 - h1; fv[6] = q4 - q3;
    fv[7] = ad1a / 32.0; fv[8] = ad1b / 31.0;
    fv[9] = ad2a / 31.0; fv[10] = ad2b / 31.0;
    fv[11] = (double)zc; fv[12] = vstd; fv[13] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 14 || C != 2 || nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute(xi);
        double s0 = (double)b[0], s1 = (double)b[1];
        for (int j = 0; j < F; j++) {
            double zn = (fv[j] - (double)mu[j]) / (double)sd[j];
            s0 += zn * (double)W[j * C + 0];
            s1 += zn * (double)W[j * C + 1];
        }
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```