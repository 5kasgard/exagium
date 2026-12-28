```hypothesis
Family: feat-resid — closed-form linear detrend of each 64-byte window, 16 handcrafted residual
features (residual sd, max|z|, mean|r|, min/max, end-vs-end mean shift, center bump, lag-1
autocorrelation of each half and of the whole, |Δx| stats, |Δr| max, half-std ratio, kurtosis,
skew), standardized, then a 24-unit ReLU MLP. The three injected anomaly types map to distinct
features: spikes -> max|r|, |Δx|, kurtosis; level shifts -> end-mean difference; frequency
changes -> autocorrelation and half-std-ratio features. This should beat label-linear, which must
learn all of these from raw bytes, at far lower inference cost (~4k instr/item: one O(d) detrend +
16x24x2 MLP, no table lookups). If dev accuracy does not exceed ~0.94 (label-linear territory),
the feature set is missing the anomaly signature and the family fails.
```

```python
"""feat-resid: closed-form linear detrend + 16 residual features + 24-unit ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1)
Weights: int32 magic 0x52464153 ('RFRA'... arbitrary), nF, H, C; then float32
mu[nF], sd[nF], W1[nF*H] row-major, b1[H], W2[H*C], b2[C]. infer.c mirrors feats() exactly."""
import json, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 24, 3e-3, 1e-4, 64, 600000, 200
NF = 16
MAGIC = 0x52464153


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def ac_rows(V):
    vm = V.mean(1, keepdims=True)
    D = V - vm
    den = (D[:, :-1] ** 2).sum(1)
    num = (D[:, :-1] * D[:, 1:]).sum(1)
    return num / (den + 1e-12)


def feats(X):
    n = X.shape[0]
    t = np.arange(64, dtype=np.float64)
    tm = 31.5
    vt = ((t - tm) ** 2).sum()
    xm = X.mean(1)
    b = ((t - tm) * (X - xm[:, None])).sum(1) / vt
    a = xm - b * tm
    R = X - a[:, None] - b[:, None] * t
    sd = np.sqrt((R * R).sum(1) / 64.0)
    F = np.empty((n, NF), dtype=np.float64)
    F[:, 0] = sd
    F[:, 1] = np.abs(R).max(1)
    F[:, 2] = np.abs(R).mean(1)
    F[:, 3] = R.min(1)
    F[:, 4] = R.max(1)
    m0 = R[:, :16].mean(1)
    m1 = R[:, 16:48].mean(1)
    m2 = R[:, 48:].mean(1)
    F[:, 5] = m2 - m0
    F[:, 6] = m1 - 0.5 * (m0 + m2)
    F[:, 7] = ac_rows(R[:, :32])
    F[:, 8] = ac_rows(R[:, 32:])
    F[:, 9] = ac_rows(R)
    D = np.diff(X, axis=1)
    F[:, 10] = np.abs(D).max(1)
    F[:, 11] = np.abs(D).mean(1)
    Dr = np.diff(R, axis=1)
    F[:, 12] = np.abs(Dr).max(1)
    s1 = np.sqrt(((R[:, :32] - R[:, :32].mean(1, keepdims=True)) ** 2).mean(1))
    s2 = np.sqrt(((R[:, 32:] - R[:, 32:].mean(1, keepdims=True)) ** 2).mean(1))
    F[:, 13] = s2 / (s1 + 1e-9)
    F[:, 14] = (R ** 4).mean(1) / (sd ** 4 + 1e-12)
    F[:, 15] = (R ** 3).mean(1) / (sd ** 3 + 1e-12)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * (6.0 / NF) ** 0.5).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * (6.0 / H) ** 0.5).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    tstep = 0
    for _ in range(min(MAX_EPOCHS, -(-SAMPLES // n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hmask = S > 0
            h = np.maximum(S, 0)
            L = h @ W2 + b2
            L = L - L.max(axis=1, keepdims=True)
            P = np.exp(L)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-resid: linear detrend + 16 residual features + 24-unit ReLU MLP.
 * ./infer weights.bin in.rec N  (weights format: see train.py) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NF 16
#define MAGIC 0x52464153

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

static double ac1(const double *v, int m) {
    double vm = 0.0;
    for (int i = 0; i < m; i++) vm += v[i];
    vm /= m;
    double num = 0.0, den = 0.0;
    for (int i = 0; i + 1 < m; i++) {
        double d = v[i] - vm;
        den += d * d;
        num += d * (v[i + 1] - vm);
    }
    return num / (den + 1e-12);
}

static void features(const unsigned char *xb, double *F) {
    double x[64], r[64];
    double s = 0.0, sxy = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = (double)xb[i]; s += x[i]; sxy += (double)i * x[i]; }
    double xm = s / 64.0, tm = 31.5, vt = 21840.0;
    double b = (sxy - tm * s) / vt, a = xm - b * tm;
    double sr = 0.0, sabs = 0.0, mn = 1e30, mx = -1e30, mabs = 0.0;
    for (int i = 0; i < 64; i++) {
        r[i] = x[i] - a - b * (double)i;
        sr += r[i] * r[i];
        double ar = fabs(r[i]);
        sabs += ar;
        if (ar > mabs) mabs = ar;
        if (r[i] < mn) mn = r[i];
        if (r[i] > mx) mx = r[i];
    }
    double sd = sqrt(sr / 64.0);
    double m0 = 0.0, m1 = 0.0, m2 = 0.0, s1 = 0.0, s2 = 0.0, sr3 = 0.0, sr4 = 0.0;
    for (int i = 0; i < 64; i++) {
        if (i < 16) m0 += r[i];
        else if (i < 48) m1 += r[i];
        else m2 += r[i];
        sr3 += r[i] * r[i] * r[i];
        sr4 += r[i] * r[i] * r[i] * r[i];
    }
    m0 /= 16.0; m1 /= 32.0; m2 /= 16.0;
    double v1 = 0.0, vm1 = 0.0;
    for (int i = 0; i < 32; i++) vm1 += r[i];
    vm1 /= 32.0;
    for (int i = 0; i < 32; i++) { double d = r[i] - vm1; v1 += d * d; }
    s1 = sqrt(v1 / 32.0);
    double v2 = 0.0, vm2 = 0.0;
    for (int i = 32; i < 64; i++) vm2 += r[i];
    vm2 /= 32.0;
    for (int i = 32; i < 64; i++) { double d = r[i] - vm2; v2 += d * d; }
    s2 = sqrt(v2 / 32.0);
    double dmax = 0.0, dsum = 0.0, drmax = 0.0;
    for (int i = 0; i + 1 < 64; i++) {
        double d = x[i + 1] - x[i], dr = r[i + 1] - r[i];
        if (fabs(d) > dmax) dmax = fabs(d);
        dsum += fabs(d);
        if (fabs(dr) > drmax) drmax = fabs(dr);
    }
    F[0] = sd;
    F[1] = mabs;
    F[2] = sabs / 64.0;
    F[3] = mn;
    F[4] = mx;
    F[5] = m2 - m0;
    F[6] = m1 - 0.5 * (m0 + m2);
    F[7] = ac1(r, 32);
    F[8] = ac1(r + 32, 32);
    F[9] = ac1(r, 64);
    F[10] = dmax;
    F[11] = dsum / 63.0;
    F[12] = drmax;
    F[13] = s2 / (s1 + 1e-9);
    F[14] = (sr4 / 64.0) / (sd * sd * sd * sd + 1e-12);
    F[15] = (sr3 / 64.0) / (sd * sd * sd + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int nF = hd[1], H = hd[2], C = hd[3];
    if (nF != NF || H < 1 || C != 2 ||
        nw != 16 + 4L * (2L * nF + (long)nF * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + nF;
    const float *W1 = sd + nF;
    const float *b1 = W1 + (long)nF * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF], Z[NF], hbuf[H > 0 ? H : 1];
    float s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        for (int j = 0; j < NF; j++) Z[j] = (F[j] - (double)mu[j]) / (double)sd[j];
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < NF; j++) a += Z[j] * (double)W1[(long)j * H + u];
            hbuf[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += (float)(hbuf[u] * (double)W2[(long)u * C + c]);
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```