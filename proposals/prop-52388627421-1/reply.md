```hypothesis
Family: label-resid — a "detrend then measure" logistic family. Instead of learning raw byte tables
(like label-linear), train.py decodes each 64-sample window, takes first/second/third differences, and
builds 12 fixed statistics designed to separate the three injected anomaly types from clean noisy
sinusoids: spike => large isolated second-difference residual; level shift => half-mean offset and a
large isolated jump; frequency change => high-frequency energy ratio and asymmetric local slope. A
class-weighted full-batch logistic regression (Adam, deterministic, no RNG) on these standardized
features is stored as a tiny weight file; infer.c recomputes the same features in C and argmaxes two
logits. Cost per item is ~a few hundred ns (a handful of passes over 64 bytes), far below any table
lookup over 64*256*2 floats, and it should generalize better than raw-byte logistic regression because
the features are invariant to phase of the carrier sinusoid. Disconfirming result: dev accuracy at or
below label-linear's would show the handcrafted statistics miss what the injected anomalies actually
perturb, and the family should be dropped.
```

```python
"""label-resid: residual-statistics logistic family for fixed-length byte time-series label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Each window is decoded to doubles, detrended by differencing, and reduced to 12 fixed statistics
(spike / level-shift / frequency-change detectors). A class-weighted logistic regression on the
standardized features is trained full-batch with Adam. Weights file: int32 magic 0x52455331, int32 F,
float32 mu[F], sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
EPOCHS, LR, L2, EPS = 3000, 0.05, 1e-4, 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    V = X.astype(np.float64) / 127.5 - 1.0
    n = V.shape[0]
    d = V[:, 1:] - V[:, :-1]          # first difference
    r = d[:, 1:] - d[:, :-1]          # second difference
    t = r[:, 1:] - r[:, :-1]          # third difference
    mu = V.mean(1, keepdims=True)
    dev = V - mu
    F = np.zeros((n, 12))
    F[:, 0] = np.abs(r).max(1)                                   # spike size
    F[:, 1] = np.abs(r).mean(1)                                  # roughness
    F[:, 2] = r.std(1)
    F[:, 3] = np.abs(d).max(1)                                   # largest step (level shift)
    F[:, 4] = np.abs(V[:, :32].mean(1) - V[:, 32:].mean(1))      # half-mean offset
    F[:, 5] = np.abs(dev).max(1)
    F[:, 6] = np.log((d * d).mean(1) + EPS) - np.log((dev * dev).mean(1) + EPS)  # hf/lf energy
    a1 = np.abs(d[:, :31]).mean(1)
    a2 = np.abs(d[:, 32:]).mean(1)
    F[:, 7] = np.log(a2 + EPS) - np.log(a1 + EPS)                # slope asymmetry (freq change)
    srt = np.sort(np.abs(r), 1)
    F[:, 8] = srt[:, -1] - srt[:, -2]                            # residual isolation (spike)
    w = np.lib.stride_tricks.sliding_window_view(V, 8)
    F[:, 9] = (w.max(-1) - w.min(-1)).max(1)                     # max local range
    F[:, 10] = V.max(1) - V.min(1)
    F[:, 11] = np.abs(t).max(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    fm, fs = F.mean(0), F.std(0)
    fs[fs < 1e-9] = 1.0
    Z = (F - fm) / fs
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = np.where(cnt > 0, len(y) / (C * np.maximum(cnt, 1.0)), 1.0)
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    sw = cw[y]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None] / len(y)
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — recomputes the 12 detrended residual statistics per
 * 64-byte window and argmaxes a logistic head. Weights file: int32 magic 0x52455331, int32 F,
 * float32 mu[F], sd[F], W[F*C], b[C]. Output: one byte per record (class index). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F < 1 || F > 1024 || nw != 8 + 4L * (2L * F + 2L * F * 2 + 2)) { /* C=2 hardcoded */
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        double v[64], d[63], r[62], t3[61];
        for (int j = 0; j < 64; j++) v[j] = xi[j] / 127.5 - 1.0;
        for (int j = 0; j < 63; j++) d[j] = v[j + 1] - v[j];
        for (int j = 0; j < 62; j++) r[j] = d[j + 1] - d[j];
        for (int j = 0; j < 61; j++) t3[j] = r[j + 1] - r[j];
        double vm = 0.0;
        for (int j = 0; j < 64; j++) vm += v[j];
        vm /= 64.0;
        double ard[63], arr[62], dev[64];
        for (int j = 0; j < 63; j++) ard[j] = fabs(d[j]);
        for (int j = 0; j < 62; j++) arr[j] = fabs(r[j]);
        for (int j = 0; j < 64; j++) dev[j] = v[j] - vm;
        /* f0 max|r|, f1 mean|r|, f2 std r, f3 max|d|, f4 half-mean offset, f5 max|dev| */
        double f0 = 0, f1 = 0, rs2 = 0, f3 = 0, f4, f5 = 0;
        for (int j = 0; j < 62; j++) { if (arr[j] > f0) f0 = arr[j]; f1 += arr[j]; rs2 += r[j] * r[j]; }
        f1 /= 62.0;
        rs2 = rs2 / 62.0 - f1 * f1; if (rs2 < 0) rs2 = 0;
        double f2 = sqrt(rs2);
        for (int j = 0; j < 63; j++) if (ard[j] > f3) f3 = ard[j];
        double m1 = 0, m2 = 0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[j + 32]; }
        f4 = fabs(m1 - m2) / 32.0;
        for (int j = 0; j < 64; j++) if (fabs(dev[j]) > f5) f5 = fabs(dev[j]);
        /* f6 log hf/lf energy, f7 slope asymmetry, f8 residual isolation, f9 max 8-window range,
           f10 range, f11 max|third diff| */
        double hfe = 0, lfe = 0;
        for (int j = 0; j < 63; j++) hfe += d[j] * d[j];
        for (int j = 0; j < 64; j++) lfe += dev[j] * dev[j];
        double f6 = log(hfe / 63.0 + 1e-9) - log(lfe / 64.0 + 1e-9);
        double a1 = 0, a2 = 0;
        for (int j = 0; j < 31; j++) a1 += ard[j];
        for (int j = 32; j < 63; j++) a2 += ard[j];
        double f7 = log(a2 / 31.0 + 1e-9) - log(a1 / 31.0 + 1e-9);
        double s1 = arr[0], s2 = 0;
        for (int j = 1; j < 62; j++) if (arr[j] > s1) { s2 = s1; s1 = arr[j]; }
        else if (arr[j] > s2) s2 = arr[j];
        double f8 = s1 - s2;
        double f9 = 0, vmin = v[0], vmax = v[0];
        for (int j = 0; j < 64; j++) { if (v[j] < vmin) vmin = v[j]; if (v[j] > vmax) vmax = v[j]; }
        for (int j = 0; j <= 56; j++) {
            double lo = v[j], hi = v[j];
            for (int u = 1; u < 8; u++) { if (v[j + u] < lo) lo = v[j + u]; if (v[j + u] > hi) hi = v[j + u]; }
            if (hi - lo > f9) f9 = hi - lo;
        }
        double f10 = vmax - vmin, f11 = 0;
        for (int j = 0; j < 61; j++) if (fabs(t3[j]) > f11) f11 = fabs(t3[j]);
        double f[12] = {f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11};
        if (F != 12) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double s[2];
        for (int c = 0; c < 2; c++) {
            double z = b[c];
            for (int j = 0; j < F; j++) z += ((f[j] - mu[j]) / sd[j]) * W[(long)j * 2 + c];
            s[c] = z;
        }
        unsigned char best = s[1] > s[0] ? 1 : 0;
        putchar(best);
    }
    fflush(stdout);
    return 0;
}
```