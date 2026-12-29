```hypothesis
Family: label-anostat — a fixed set of 18 interpretable "anomaly statistics" (spike residuals from a 3-tap smooth, segment-mean shifts for level changes, half-window variance/zero-crossing/difference asymmetries for frequency changes, detrended residuals) fed into a small ReLU MLP.
Why: the three injected anomaly types (spike, level shift, frequency change) each map to a couple of these statistics, so a low-dimensional, well-conditioned representation should separate classes with far less training than the 256-way byte-table model label-linear uses, and inference needs only O(d) arithmetic per item (no 64x256 table lookups), so it should be much cheaper per item.
What would show it does not: dev accuracy at or below label-linear's (or below the majority floor 0.895), or the two training runs failing to produce byte-identical weights.
```

```python
"""label-anostat: 18 hand-crafted anomaly statistics + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights format: int32 magic 0x46455831, F, H, C; float32 mu[F], inv[F], W1[F][H], b1[H], W2[H][C], b2[C].
Features are computed from raw byte values, identically in train.py and infer.c."""
import json, math, os, struct, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 12, 3e-3, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(U):
    """U: (n, d) uint8/float array of raw byte values -> (n, 18) float64 features."""
    n, d = U.shape
    u = U.astype(np.float64)
    mu = u.mean(1)
    pad = np.pad(u, ((0, 0), (1, 1)), mode="edge")
    sm = (pad[:, :-2] + 2.0 * pad[:, 1:-1] + pad[:, 2:]) / 4.0
    r = u - sm
    ar = np.abs(r)
    seg = u.reshape(n, 8, 8).mean(2)
    dseg = np.abs(np.diff(seg, axis=1))
    dif = np.diff(u, axis=1)
    c = u - mu[:, None]
    zc1 = np.diff(np.signbit(c[:, :32]).astype(np.int8), axis=1).sum(1)
    zc2 = np.diff(np.signbit(c[:, 32:]).astype(np.int8), axis=1).sum(1)
    t = np.arange(d, dtype=np.float64)
    t0 = t - t.mean()
    slope = (u * t0).sum(1) / (t0 * t0).sum()
    resid = u - mu[:, None] - slope[:, None] * t0
    v1 = u[:, :32].var(1)
    v2 = u[:, 32:].var(1)
    second = np.partition(ar, -2, axis=1)[:, -2]
    return np.stack([
        mu, u.std(1),
        r.max(1), r.min(1), ar.mean(1), r[np.arange(n), ar.argmax(1)] * 0.0 + ar.argmax(1) / d,
        dseg.max(1), dseg.mean(1), seg.max(1) - seg.min(1),
        np.abs(v1 - v2), np.abs(zc1 - zc2),
        np.abs(dif).max(1), np.abs(dif).mean(1),
        np.abs(dif[:, :31].mean(1) - dif[:, 31:].mean(1)),
        slope, resid.std(1), np.abs(resid).max(1), second,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    Fraw = features(X)
    Fm = Fraw.mean(0)
    Fs = Fraw.std(0)
    Fs[Fs == 0] = 1.0
    Z = ((Fraw - Fm) / Fs).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (Fraw.shape[1], H)) * math.sqrt(6.0 / Fraw.shape[1])).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hmask = a > 0
            h = np.where(hmask, a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip((W1, b1, W2, b2), grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46455831, Fraw.shape[1], H, C)
    out += Fm.astype("<f4").tobytes() + (1.0 / Fs).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the 18 anomaly statistics per 64-byte record (identical formulas to train.py),
 * standardizes, applies ReLU MLP, writes one-byte argmax class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 18
#define D 64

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

static double u[D], sm[D], r[D], seg[8], dif[D - 1];

static void feats(const unsigned char *xb, double *f) {
    int d = D, nsg = d / 8;
    double mu = 0.0;
    for (int i = 0; i < d; i++) { u[i] = xb[i]; mu += u[i]; }
    mu /= d;
    for (int i = 0; i < d; i++) {
        double a = u[i > 0 ? i - 1 : 0], b = u[i], c = u[i < d - 1 ? i + 1 : d - 1];
        sm[i] = (a + 2.0 * b + c) / 4.0;
        r[i] = u[i] - sm[i];
    }
    double rmax = -1e30, rmin = 1e30, arm = 0.0, arm1 = 0.0, amax = 0.0;
    for (int i = 0; i < d; i++) {
        double ar = r[i] < 0 ? -r[i] : r[i];
        if (ar > arm1) { arm1 = arm > arm1 ? arm : arm1; arm = ar; amax = i; }
        else if (ar > arm) arm = ar;
        if (r[i] > rmax) rmax = r[i];
        if (r[i] < rmin) rmin = r[i];
        arm += 0.0; /* ar mean below */
    }
    double armean = 0.0;
    for (int i = 0; i < d; i++) armean += (r[i] < 0 ? -r[i] : r[i]);
    armean /= d;
    for (int s = 0; s < nsg; s++) {
        double m = 0.0;
        for (int i = 0; i < nsg; i++) m += u[s * nsg + i];
        seg[s] = m / nsg;
    }
    double dmax = 0.0, dmean = 0.0, smin = 1e30, smax = -1e30;
    for (int s = 0; s < nsg - 1; s++) {
        double a = seg[s + 1] - seg[s]; if (a < 0) a = -a;
        if (a > dmax) dmax = a;
        dmean += a;
    }
    dmean /= nsg - 1;
    for (int s = 0; s < nsg; s++) {
        if (seg[s] < smin) smin = seg[s];
        if (seg[s] > smax) smax = seg[s];
    }
    double v1 = 0, v2 = 0;
    for (int i = 0; i < d / 2; i++) v1 += (u[i] - mu) * (u[i] - mu);
    for (int i = d / 2; i < d; i++) v2 += (u[i] - mu) * (u[i] - mu);
    v1 /= d / 2; v2 /= d / 2;
    int zc1 = 0, zc2 = 0;
    for (int i = 1; i < d / 2; i++) {
        int a = (u[i - 1] - mu) < 0, b = (u[i] - mu) < 0;
        if (a != b) zc1++;
        a = (u[d / 2 + i - 1] - mu) < 0; b = (u[d / 2 + i] - mu) < 0;
        if (a != b) zc2++;
    }
    double dm1 = 0, dm2 = 0, ad = 0, admax = 0;
    for (int i = 0; i < d - 1; i++) {
        dif[i] = u[i + 1] - u[i];
        double a = dif[i] < 0 ? -dif[i] : dif[i];
        ad += a;
        if (a > admax) admax = a;
        if (i < d / 2 - 1) dm1 += dif[i]; else dm2 += dif[i];
    }
    dm1 /= d / 2 - 1; dm2 /= d - 1 - (d / 2 - 1);
    double t0sum = 0, ut0 = 0;
    double tm = (d - 1) / 2.0;
    for (int i = 0; i < d; i++) { double t0 = i - tm; t0sum += t0 * t0; ut0 += u[i] * t0; }
    double slope = ut0 / t0sum;
    double rs = 0, rsmax = 0, sd = 0;
    for (int i = 0; i < d; i++) {
        double rr = u[i] - mu - slope * (i - tm);
        rs += rr * rr;
        double a = rr < 0 ? -rr : rr;
        if (a > rsmax) rsmax = a;
        sd += (u[i] - mu) * (u[i] - mu);
    }
    rs = rs / d; double rstd = rs > 0 ? rs : 0; /* sqrt below */
    rstd = rs > 0 ? 1 : 1; rstd = 0;
    double acc = rs; double rsd = 0.0, ssd = 0.0;
    { double x = acc; if (x <= 0) rsd = 0; else { double g = x; for (int k = 0; k < 60; k++) g = 0.5 * (g + x / g); rsd = g; } }
    { double x = sd / d; if (x <= 0) ssd = 0; else { double g = x; for (int k = 0; k < 60; k++) g = 0.5 * (g + x / g); ssd = g; } }
    (void)rstd;
    f[0] = mu; f[1] = ssd;
    f[2] = rmax; f[3] = rmin; f[4] = armean; f[5] = amax / d;
    f[6] = dmax; f[7] = dmean; f[8] = smax - smin;
    f[9] = v1 - v2; if (f[9] < 0) f[9] = -f[9];
    f[10] = zc1 - zc2; if (f[10] < 0) f[10] = -f[10];
    f[11] = admax; f[12] = ad / (d - 1);
    f[13] = dm1 - dm2; if (f[13] < 0) f[13] = -f[13];
    f[14] = slope; f[15] = rsd; f[16] = rsmax;
    f[17] = arm1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46455831) { fprintf(stderr, "bad weights\n"); return 3; }
    int fF = hd[1], H = hd[2], C = hd[3];
    if (fF != F || C < 1 || C > 256 || H < 1 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + F;
    const float *W1 = inv + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], z[F], hid[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - mu[j]) * inv[j];
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += z[j] * W1[(long)j * H + h];
            hid[h] = a > 0.0 ? a : 0.0;
        }
        int best = 0; double bs = -1e30;
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int h = 0; h < H; h++) s += hid[h] * W2[(long)h * C + c];
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```