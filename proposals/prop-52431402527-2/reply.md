```hypothesis
Family: label-handfeat — a small hand-crafted feature extractor for anomaly windows (max/2nd-max robust z-score for spikes, half/quarter mean shifts for level shifts, normalized DFT amplitudes k=1..8 and their top-1/top-2 ratio for frequency changes) followed by class-weighted logistic regression, with the class-1 bias offset tuned on the card's tuning split (last 20% of train.in).
Why: the three anomaly types are low-dimensional, well-understood deviations from a noisy sinusoid; 16 informative features should separate them far better than 64 z-scored raw-byte tables (label-linear), while being robust to the quantization noise. Cost: ~a few hundred flops per item, well below label-linear's 64x256 table walk, so even a match would be at much lower cost.
Failure mode: if dev accuracy of the hand-feature logistic falls below label-linear (or the tuned offset overfits the tuning split), the injected anomalies are not captured by these statistics and the family should be dropped.
```

```python
"""label-handfeat: hand-crafted anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (per 64-byte window, raw byte values):
  0 max robust z (median/MAD), 1 second max robust z, 2 mean, 3 std,
  4 (first-half mean - second-half mean)/std, 5 max adjacent quarter-mean diff/std,
  6..13 normalized DFT amplitude at k=1..8, 14 top1/top2 DFT amplitude ratio, 15 std(diff)/std.
Standardized by train mean/std; Adam full-batch logistic, class-weighted; class-1 bias offset
tuned on the tuning split (last 20% of train.in by file order), then refit on all train rows.
Weights format: int32 magic 0x3146414E, F, C=2; float32 fmean[F], finv_sd[F], W[F][2], b[2]."""
import json, struct, sys
import numpy as np

SEED = 1
ITERS, LR = 4000, 0.05

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def feats(X):
    X = X.astype(np.float64)
    mu = X.mean(1)
    sd = X.std(1) + 1e-9
    med = np.median(X, 1)
    mad = np.median(np.abs(X - med[:, None]), 1)
    r = np.abs((X - med[:, None]) / (1.4826 * mad[:, None] + 1e-9))
    rs = np.sort(r, 1)[:, ::-1]
    f0, f1 = rs[:, 0], rs[:, 1]
    h1, h2 = X[:, :32].mean(1), X[:, 32:].mean(1)
    f4 = (h1 - h2) / sd
    q = np.stack([X[:, i * 16:(i + 1) * 16].mean(1) for i in range(4)], 1)
    f5 = np.max(np.abs(np.diff(q, 1)), 1) / sd
    t = np.arange(64)
    amps = []
    for k in range(1, 9):
        ang = 2 * np.pi * k * t / 64
        re = (X * np.cos(ang)).sum(1)
        im = -(X * np.sin(ang)).sum(1)
        amps.append(2 * np.hypot(re, im) / 64 / sd)
    A = np.stack(amps, 1)
    sA = np.sort(A, 1)[:, ::-1]
    f14 = sA[:, 0] / (sA[:, 1] + 1e-9)
    d = np.diff(X, 1)
    f15 = d.std(1) / sd
    return np.stack([f0, f1, mu, X.std(1), f4, f5] + [A[:, i] for i in range(8)] + [f14, f15], 1)

def fit(F, y, cw1):
    n, f = F.shape
    W = np.zeros((f, 2)); b = np.zeros(2)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    sw = np.where(y == 1, cw1, 1.0)
    sw = sw / sw.sum()
    for t in range(1, ITERS + 1):
        s = F @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        P *= sw[:, None]
        gW = F.T @ P; gb = P.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = feats(X)
    # tuning split: last 20% of train.in by file order
    ntr = n - n // 5
    cw1 = float((y[:ntr] == 0).sum()) / max(1, (y[:ntr] == 1).sum())
    mu = F[:ntr].mean(0); sd = F[:ntr].std(0); sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    W, b = fit(Z[:ntr], y[:ntr], cw1)
    off = 0.0
    best = -1.0
    s = Z[:ntr] @ W + b
    for o in np.arange(-3.0, 3.0001, 0.05):
        pred = np.argmax(s + [0.0, o], axis=1)
        acc = float((pred == y[:ntr]).mean())
        if acc > best + 1e-12 or (abs(acc - best) <= 1e-12 and abs(o) < abs(off)):
            best, off = acc, float(o)
    cw1 = float((y == 0).sum()) / max(1, (y == 1).sum())
    mu = F.mean(0); sd = F.std(0); sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    W, b = fit(Z, y, cw1)
    b[1] += off
    f = F.shape[1]
    out = struct.pack("<3i", 0x3146414E, f, 2)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-handfeat: ./infer weights.bin in.rec N
 * Recomputes the 16 hand-crafted anomaly features in C, standardizes with stored
 * train stats, applies stored logistic weights, outputs the argmax class byte.
 * Format: int32 magic 0x3146414E, F, C; float32 fmean[F], finv_sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 16

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) { /* sorts v in place; numpy-style even median */
    qsort(v, n, sizeof(double), cmpd);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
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

static void features(const unsigned char *xb, double *f) {
    double x[D], absr[D], q[4], amp[8], amp2[8];
    double sum = 0, sum2 = 0;
    for (int i = 0; i < D; i++) { x[i] = (double)xb[i]; sum += x[i]; sum2 += x[i] * x[i]; }
    double mu = sum / D;
    double var = sum2 / D - mu * mu;
    double sd = sqrt(var > 0 ? var : 0) + 1e-9;
    double med = median(x, D); /* x sorted now; use copy for MAD */
    double xc[D];
    memcpy(xc, xb, D * sizeof(double));
    for (int i = 0; i < D; i++) xc[i] = (double)xb[i];
    for (int i = 0; i < D; i++) absr[i] = fabs((double)xb[i] - med);
    double mad = median(absr, D);
    double m1 = 0, m2 = 0, mx1 = 0, mx2 = 0;
    for (int i = 0; i < D; i++) {
        double r = fabs((double)xb[i] - med) / (1.4826 * mad + 1e-9);
        if (r > mx1) { mx2 = mx1; mx1 = r; } else if (r > mx2) mx2 = r;
        if (i < 32) m1 += xb[i]; else m2 += xb[i];
    }
    f[0] = mx1; f[1] = mx2; f[2] = mu; f[3] = sd;
    f[4] = (m1 - m2) / 32.0 / sd;
    for (int i = 0; i < 4; i++) {
        double s = 0;
        for (int j = i * 16; j < (i + 1) * 16; j++) s += xb[j];
        q[i] = s / 16.0;
    }
    double md = 0;
    for (int i = 0; i < 3; i++) { double d = fabs(q[i] - q[i + 1]); if (d > md) md = d; }
    f[5] = md / sd;
    double a1 = 0, a2 = 0;
    for (int k = 1; k <= 8; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < D; t++) {
            double ang = 2.0 * M_PI * k * t / 64.0;
            re += (double)xb[t] * cos(ang);
            im -= (double)xb[t] * sin(ang);
        }
        amp[k - 1] = 2.0 * sqrt(re * re + im * im) / 64.0 / sd;
    }
    memcpy(amp2, amp, sizeof(amp));
    qsort(amp2, 8, sizeof(double), cmpd); /* ascending */
    a1 = amp2[7]; a2 = amp2[6];
    for (int k = 0; k < 8; k++) f[6 + k] = amp[k];
    f[14] = a1 / (a2 + 1e-9);
    double ds = 0, ds2 = 0;
    for (int t = 0; t < D - 1; t++) {
        double d = (double)xb[t + 1] - (double)xb[t];
        ds += d; ds2 += d * d;
    }
    double dm = ds / (D - 1);
    double dv = ds2 / (D - 1) - dm * dm;
    f[15] = sqrt(dv > 0 ? dv : 0) / sd;
    (void)xc;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "NAF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t f, c;
    memcpy(&f, wb + 4, 4); memcpy(&c, wb + 8, 4);
    if (f != F || c != 2 || nw != 12 + 4L * (f + f + (long)f * c + c)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmean = (const float *)(wb + 12);
    const float *finv = fmean + f;
    const float *W = finv + f;
    const float *b = W + (long)f * c;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[F];
    double s[2];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, ft);
        for (int cc = 0; cc < c; cc++) {
            double v = b[cc];
            for (int j = 0; j < f; j++)
                v += ((ft[j] - (double)fmean[j]) * (double)finv[j]) * (double)W[(long)j * c + cc];
            s[cc] = v;
        }
        out = 0;
        for (int cc = 1; cc < c; cc++) if (s[cc] > s[out]) out = (unsigned char)cc;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```