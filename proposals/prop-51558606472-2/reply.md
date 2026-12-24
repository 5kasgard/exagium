```hypothesis
Family: label-statlog — hand-crafted time-series statistic features + L2 logistic regression (new family, not a table/kNN/n-gram/GBDT model).
Why: the anomalies are defined by generative mechanics — a one-sample spike (huge first/second difference and deviation from a moving average), a level shift (first-half vs second-half mean gap), a frequency change (half-window spectral power ratios and peak-bin moves). A ~21-dim feature vector of gap/diff/spectral statistics makes these nearly linearly separable, unlike label-linear which must learn byte-level lookup tables from only ~400 positive examples. Full-batch Adam is deterministic, trains in seconds, and inference is O(64 + small DFTs) per item — cheap.
Evidence it fails: if dev accuracy is not above label-linear's (and the majority 89.5% floor), or if FP mismatch between numpy features and the C reimplementation flips predictions (checkable by comparing dev accuracy between a Python scorer and infer.c), the family does not transfer.
```

```python
"""label-statlog: hand-crafted time-series statistic features + L2 logistic regression for
binary anomaly windows (64 ordinal bytes). Deterministic full-batch Adam; no RNG.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x31544653, nf, C; float32 mu[nf], sd[nf], W[nf*C], b[C], thr."""
import json, struct, sys

import numpy as np

MAGIC = 0x31544653
EPOCHS, LR, L2 = 2000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    xr = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    t = np.arange(64.0)
    tc = t - t.mean()
    fs = []
    m = xr.mean(1)
    fs.append(m)
    fs.append(xr.std(1))
    fs.append(np.abs(xr - m[:, None]).max(1))
    d1 = np.diff(xr, axis=1)
    fs.append(np.abs(d1).max(1))
    d2 = np.diff(xr, 2, axis=1)
    fs.append(np.abs(d2).max(1))
    fs.append(xr[:, 32:].mean(1) - xr[:, :32].mean(1))
    sl = (xr * tc).mean(1)
    fs.append(sl)
    r = xr - (sl / (tc * tc).mean())[:, None] * tc
    fs.append(r.std(1))
    mv = np.empty_like(xr)
    for i in range(64):
        lo, hi = max(0, i - 2), min(64, i + 3)
        mv[:, i] = xr[:, lo:hi].mean(1)
    fs.append(np.abs(xr - mv).max(1))
    s1 = d1[:, :32].std(1)
    s2 = d1[:, 32:].std(1)
    fs.append(s2 / (s1 + 1e-6))
    F = np.fft.rfft(xr, axis=1)
    P = np.abs(F[:, 1:33]) ** 2
    tot = P.sum(1) + 1e-9
    for a, b in [(0, 3), (3, 8), (8, 16), (16, 32)]:
        fs.append(np.log(P[:, a:b].sum(1) + 1e-9) - np.log(tot))
    F1 = np.fft.rfft(xr[:, :32], axis=1)
    F2 = np.fft.rfft(xr[:, 32:], axis=1)
    P1 = np.abs(F1[:, 1:17]) ** 2
    P2 = np.abs(F2[:, 1:17]) ** 2
    for a, b in [(0, 2), (2, 4), (4, 8), (8, 16)]:
        fs.append(np.log(P2[:, a:b].sum(1) + 1e-9) - np.log(P1[:, a:b].sum(1) + 1e-9))
    fs.append(P.argmax(1).astype(np.float64))
    fs.append(P1.argmax(1).astype(np.float64))
    fs.append(P2.argmax(1).astype(np.float64))
    return np.stack(fs, 1)


def fit(F, y, C):
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd == 0.0, 1.0, sd)
    Z = (F - mu) / sd
    n, k = Z.shape
    W = np.zeros((k, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        Pm = np.exp(S)
        Pm /= Pm.sum(1, keepdims=True)
        G = (Pm - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, W, b


def main():
    card = json.load(open(sys.argv[1]))
    assert card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = feats(X)
    # threshold tuned on the card's tuning split (last 20% of train.in, file order)
    ntr = (n * 4) // 5
    mu, sd, W, b = fit(F[:ntr], y[:ntr], 2)
    Zt = (F[ntr:] - mu) / sd
    S = Zt @ W + b
    p1 = 1.0 / (1.0 + np.exp(-(S[:, 1] - S[:, 0])))
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.20, 0.81, 0.05):
        acc = ((p1 >= thr).astype(np.int64) == y[ntr:]).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    # final fit on all of train
    mu, sd, W, b = fit(F, y, 2)
    out = struct.pack("<3i", MAGIC, F.shape[1], 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += struct.pack("<f", best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statlog: ./infer weights.bin in.rec N
 * Recomputes the same 21 statistic features in double, z-scores with stored mu/sd,
 * logistic scores, threshold on p(class 1). Weights: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846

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

static double dmean(const double *x, int n) { double s = 0; for (int i = 0; i < n; i++) s += x[i]; return s / n; }
static double dstd(const double *x, int n, double m) {
    double v = 0; for (int i = 0; i < n; i++) { double d = x[i] - m; v += d * d; } return sqrt(v / n);
}

/* power spectrum bins 1..nbins of a real length-N signal (matches numpy rfft magnitudes) */
static void dft_pow(const double *x, int N, int nbins, double *P) {
    for (int k = 1; k <= nbins; k++) {
        double sr = 0, si = 0;
        for (int j = 0; j < N; j++) {
            double a = 2.0 * PI * j * k / N;
            sr += x[j] * cos(a);
            si -= x[j] * sin(a);
        }
        P[k - 1] = sr * sr + si * si;
    }
}

#define NF 21

static void features(const unsigned char *xb, double *f) {
    double x[64], mv[64], d1[63], d2[62], tc[64], Pf[32], P1[16], P2[16];
    for (int i = 0; i < 64; i++) { x[i] = xb[i] * (8.0 / 255.0) - 4.0; tc[i] = i - 31.5; }
    double m = dmean(x, 64), sd = dstd(x, 64, m);
    f[0] = m; f[1] = sd;
    double mx = 0; for (int i = 0; i < 64; i++) { double a = fabs(x[i] - m); if (a > mx) mx = a; } f[2] = mx;
    for (int i = 0; i < 63; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < 62; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    mx = 0; for (int i = 0; i < 63; i++) { double a = fabs(d1[i]); if (a > mx) mx = a; } f[3] = mx;
    mx = 0; for (int i = 0; i < 62; i++) { double a = fabs(d2[i]); if (a > mx) mx = a; } f[4] = mx;
    double mh1 = dmean(x, 32), mh2 = dmean(x + 32, 32);
    f[5] = mh2 - mh1;
    double sl = dmean_of_prod: 0;
    /* slope feature */
    { double s = 0; for (int i = 0; i < 64; i++) s += x[i] * tc[i]; sl = s / 64.0; }
    f[6] = sl;
    double tctc = 0; for (int i = 0; i < 64; i++) tctc += tc[i] * tc[i]; tctc /= 64.0;
    double res[64];
    for (int i = 0; i < 64; i++) res[i] = x[i] - (sl / tctc) * tc[i];
    f[7] = dstd(res, 64, dmean(res, 64));
    for (int i = 0; i < 64; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > 64 ? 64 : i + 3;
        mv[i] = dmean(x + lo, hi - lo);
    }
    mx = 0; for (int i = 0; i < 64; i++) { double a = fabs(x[i] - mv[i]); if (a > mx) mx = a; } f[8] = mx;
    double s1m = dmean(d1, 32), s2m = dmean(d1 + 32, 31);
    double s1 = dstd(d1, 32, s1m), s2 = dstd(d1 + 32, 31, s2m);
    f[9] = s2 / (s1 + 1e-6);
    dft_pow(x, 64, 32, Pf);
    double tot = 1e-9; for (int i = 0; i < 32; i++) tot += Pf[i];
    double bands[4][2] = {{0,3},{3,8},{8,16},{16,32}};
    for (int b = 0; b < 4; b++) {
        double s = 1e-9; for (int i = (int)bands[b][0]; i < (int)bands[b][1]; i++) s += Pf[i];
        f[10 + b] = log(s) - log(tot);
    }
    dft_pow(x, 32, 16, P1);
    dft_pow(x + 32, 32, 16, P2);
    double hb[4][2] = {{0,2},{2,4},{4,8},{8,16}};
    for (int b = 0; b < 4; b++) {
        double a1 = 1e-9, a2 = 1e-9;
        for (int i = (int)hb[b][0]; i < (int)hb[b][1]; i++) { a1 += P1[i]; a2 += P2[i]; }
        f[14 + b] = log(a2) - log(a1);
    }
    int g = 0; for (int i = 1; i < 32; i++) if (Pf[i] > Pf[g]) g = i; f[18] = g;
    g = 0; for (int i = 1; i < 16; i++) if (P1[i] > P1[g]) g = i; f[19] = g;
    g = 0; for (int i = 1; i < 16; i++) if (P2[i] > P2[g]) g = i; f[20] = g;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x31544653 || nf != NF || C != 2 || nf < 1 || nf > 1024 ||
        nw != 12L + 4L * (2 * (long)nf + (long)nf * C + C + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf, *W = sd + nf, *b = W + (long)nf * C;
    float thr; memcpy(&thr, wb + 12 + 4L * (2 * (long)nf + (long)nf * C + C), 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double s[2];
        for (int c = 0; c < 2; c++) {
            double sc = b[c];
            for (int j = 0; j < nf; j++) sc += ((f[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)j * C + c];
            s[c] = sc;
        }
        double p1 = 1.0 / (1.0 + exp(-(s[1] - s[0])));
        unsigned char out = p1 >= (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```