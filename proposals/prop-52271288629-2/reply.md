```hypothesis
Family: feat-mlp-detrend — a small MLP over 17 robust, anomaly-specific features of the decoded
64-sample window (median, residual sd/max/skew, first-vs-last-half mean shift, mid-vs-edge shift,
per-half zero-crossing counts, diff stats, fraction beyond 2 sd, LS slope, deciles). The three
injected anomaly types map directly onto these statistics (spike → rmax/residual tail; level shift →
half-shift/mm; frequency change → zc1−zc2 and diff stats), so a shallow model on them should beat the
raw-byte table families (label-linear ≈ near-baseline) while running far cheaper than feat-mlp's
493k instr/item — the C side is one sort of 64 floats plus a 17×12×2 forward pass (~3–5k instr).
It fails if hand features miss the anomaly geometry: dev accuracy at or below the feat-mlp-era
floor (~0.93) would show the feature set is inadequate.
```
```python
"""feat-mlp-detrend: MLP on robust anomaly features of fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x46414631, nfeat F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 2000000, 400
NF = 17


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    ys = np.sort(y, axis=1)
    med = 0.5 * (ys[:, 31] + ys[:, 32])
    r = y - med[:, None]
    mean = y.mean(1)
    sd = y.std(1) + 1e-12
    s = r > 0
    zc = (s[:, 1:] != s[:, :-1]).sum(1)
    d = np.abs(np.diff(y, axis=1))
    idx = np.arange(64) - 31.5
    F = np.stack([
        mean,                                    # 0 mean
        sd,                                      # 1 sd
        med,                                     # 2 median
        r.std(1),                                # 3 residual sd
        r.max(1),                                # 4 max residual (spike +)
        -r.min(1),                               # 5 max residual (spike -)
        np.abs(r).mean(1),                       # 6 mean |residual|
        y[:, 40:].mean(1) - y[:, :24].mean(1),   # 7 tail-vs-head level shift
        mean - med,                              # 8 mean-median (asymmetry)
        zc[:, :32].astype(np.float64),           # 9 zero crossings first half
        zc[:, 32:].astype(np.float64),           # 10 zero crossings second half
        d.mean(1),                               # 11 mean |first diff|
        d.max(1),                                # 12 max |first diff|
        (r ** 3).mean(1) / (sd ** 3),            # 13 residual skew
        (np.abs(r) > 2 * sd[:, None]).mean(1),   # 14 fraction beyond 2 sd
        (idx * y).sum(1) / (idx * idx).sum(),    # 15 LS slope
        ys[:, 57] - ys[:, 6],                    # 16 decile range
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(0), F.std(0) + 1e-12
    Z = ((F - mu) / sd).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * np.sqrt(6.0 / NF)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * np.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    params = [W1, b1, W2, b2]
    t = 0
    for _ in range(min(MAX_EPOCHS, math_ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46414631, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


def math_ceil(x):
    import math
    return math.ceil(x)


if __name__ == "__main__":
    main()
```
```c
/* feat-mlp-detrend: ./infer weights.bin in.rec N
 * Reads weights (magic 0x46414631, F, H, C; mu, sd, W1, b1, W2, b2 as float32),
 * computes the 17 robust features per 64-byte record, forward pass, argmax class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 17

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

static void isort(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static void features(const unsigned char *xi, int d, double *F) {
    double y[64], ys[64];
    if (d > 64) d = 64;
    double mean = 0.0;
    for (int j = 0; j < d; j++) { y[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += y[j]; }
    mean /= d;
    double var = 0.0;
    for (int j = 0; j < d; j++) { double e = y[j] - mean; var += e * e; }
    double sd = 0.0;
    for (int j = 0; j < d; j++) ys[j] = y[j];
    isort(ys, d);
    double med = 0.5 * (ys[d / 2 - 1] + ys[d / 2]);
    for (int j = 0; j < d; j++) { double e = y[j] - mean; var += 0; }
    var = 0.0;
    for (int j = 0; j < d; j++) { double e = y[j] - mean; var += e * e; }
    sd = var / d; sd = sd > 0 ? sd : 1e-12;
    /* sqrt */
    double s = sd, prev = 0;
    for (int it = 0; it < 40 && s != prev; it++) { prev = s; s = 0.5 * (s + var / d / s); }
    sd = s + 1e-12;
    double rmax = -1e30, rmin = 1e30, rabsm = 0, r3 = 0, rstd = 0, frac = 0;
    for (int j = 0; j < d; j++) {
        double r = y[j] - med, ar = r > 0 ? r : -r;
        if (r > rmax) rmax = r;
        if (r < rmin) rmin = r;
        rabsm += ar; r3 += r * r * r; rstd += r * r;
        if (ar > 2 * sd) frac += 1.0;
    }
    rabsm /= d; r3 /= d; rstd = rstd / d; frac /= d;
    double rs = rstd, pr = 0;
    for (int it = 0; it < 40 && rs != pr; it++) { pr = rs; rs = 0.5 * (rs + rstd / rs); }
    rstd = rs;
    double sh = 0.0;
    for (int j = 40; j < d; j++) sh += y[j];
    for (int j = 0; j < 24; j++) sh -= y[j];
    sh /= (d - 40 > 0 ? d - 40 : 1); sh /= 24.0; sh *= 24.0 / (d - 40 > 0 ? d - 40 : 1);
    /* recompute cleanly: mean(y[40:]) - mean(y[:24]) */
    double a = 0, b2m = 0;
    for (int j = 40; j < d; j++) a += y[j];
    for (int j = 0; j < 24; j++) b2m += y[j];
    sh = a / (d - 40) - b2m / 24.0;
    int zc1 = 0, zc2 = 0;
    for (int j = 1; j < d; j++) {
        if (((y[j] - med) > 0) != ((y[j - 1] - med) > 0)) { if (j <= 32) zc1++; else zc2++; }
    }
    double dm = 0, dmx = 0;
    for (int j = 1; j < d; j++) {
        double dd = y[j] - y[j - 1]; if (dd < 0) dd = -dd;
        dm += dd; if (dd > dmx) dmx = dd;
    }
    dm /= d - 1;
    double slope = 0; const double si = 31.5;
    for (int j = 0; j < d; j++) slope += (j - si) * y[j];
    slope /= (64.0 * 64.0 * 64.0 / 12.0);
    F[0] = mean; F[1] = sd; F[2] = med; F[3] = rstd;
    F[4] = rmax; F[5] = -rmin; F[6] = rabsm; F[7] = sh;
    F[8] = mean - med; F[9] = (double)zc1; F[10] = (double)zc2;
    F[11] = dm; F[12] = dmx; F[13] = r3 / (sd * sd * sd);
    F[14] = frac; F[15] = slope; F[16] = ys[57] - ys[6];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x41 || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t H = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (F != NF || H < 1 || C != 2 ||
        nw != 16L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double Fv[NF], Z[NF];
    double hid[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, 64, Fv);
        for (int f = 0; f < NF; f++) Z[f] = (Fv[f] - (double)mu[f]) / (double)sd[f];
        int bestc = 0;
        double best = -1e300;
        for (int c = 0; c < C; c++) {
            double s = (double)b2[c];
            for (int u = 0; u < H; u++) {
                double a = (double)b1[u];
                for (int f = 0; f < NF; f++) a += Z[f] * (double)W1[(long)f * H + u];
                double h = a > 0.0 ? a : 0.0;
                hid[u] = h;
                s += h * (double)W2[(long)u * C + c];
            }
            /* b2 added once; subtract extra: recompute properly below */
            s = (double)b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * (double)W2[(long)u * C + c];
            if (c == 0 || s > best) { best = s; bestc = c; }
        }
        unsigned char out = (unsigned char)bestc;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```