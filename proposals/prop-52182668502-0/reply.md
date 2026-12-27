```hypothesis
Family: handfeat-glm — a tiny generality-free feature extractor + L2 logistic head tuned by a decision-threshold sweep.
The card says the three anomaly types are an impulsive spike (+-8 sd), a level shift (+6 sd), and a frequency change on smooth quantized sinusoids. Twelve cheap deterministic per-window features target exactly these: max/mean/rms of the residual after a 5-tap binomial smooth (spike, freq change), an 8-vs-8 sample step detector and half-window mean gap (level shift), residual and raw zero-crossing rates, second-difference energy, residual/raw variance ratio, lag-1 residual autocorrelation, max first difference, and max 8-wide residual mean. A linear head on 12 z-scored features should beat the 64-table logistic (label-linear, 0.9595) because features are pre-invariant to phase, and inference is ~12 short loops over 64 bytes — a few hundred instructions per item, near the cheap end of the front. If dev accuracy lands at or below ~0.955, the features are not separating the three anomaly types and the family fails.
```
```python
"""handfeat-glm: 12 hand-crafted anomaly features + L2 logistic head + tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: zero init, no RNG, single thread)
Features per 64-byte window (decoded x = b*8/255 - 4): 5-tap binomial smooth -> residual r.
 f0 max|r|, f1 mean|r|, f2 rms(r), f3 max_t |mean(x[t-8:t])-mean(x[t:t+8])|, f4 |mean(x[32:])-mean(x[:32])|,
 f5 zero-crossing rate of r, f6 mean |second difference of x|, f7 mean(r^2)/(var(x)+1e-6),
 f8 zero-crossing rate of x-mean(x), f9 lag-1 autocorr of r, f10 max |first difference of x|,
 f11 max_t |mean(r[t:t+8])|.
Logistic (Adam, full batch) on z-scored features; decision threshold swept on the card's tuning split
(last 20% of train.in, file order) to maximise accuracy. Then refit-free: weights are final.
Weights file: int32 magic 0x48414E31, int32 F; float64 mean[F], sd[F], w[F]; float64 b, thr."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

F = 12
MAGIC = 0x48414E31
LR, ITERS, L2 = 0.1, 1500, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    x = B.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    pad = np.concatenate([x[:, :1], x[:, :1], x, x[:, -1:], x[:, -1:]], axis=1)
    w = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    sm = sum(w[k] * pad[:, k:k + d] for k in range(5))
    r = x - sm
    cx = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    cr = np.concatenate([np.zeros((n, 1)), np.cumsum(r, axis=1)], axis=1)
    f3 = np.zeros(n)
    for t in range(8, d - 7):
        f3 = np.maximum(f3, np.abs((cx[:, t] - cx[:, t - 8]) / 8.0 - (cx[:, t + 8] - cx[:, t]) / 8.0))
    f11 = np.zeros(n)
    for t in range(0, d - 7):
        f11 = np.maximum(f11, np.abs((cr[:, t + 8] - cr[:, t]) / 8.0))
    mxv = x.mean(axis=1, keepdims=True)
    f = np.empty((n, F))
    f[:, 0] = np.abs(r).max(axis=1)
    f[:, 1] = np.abs(r).mean(axis=1)
    f[:, 2] = np.sqrt((r * r).mean(axis=1))
    f[:, 3] = f3
    f[:, 4] = np.abs(x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1))
    f[:, 5] = (r[:, :-1] * r[:, 1:] < 0).mean(axis=1)
    f[:, 6] = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]).mean(axis=1)
    f[:, 7] = (r * r).mean(axis=1) / (((x - mxv) ** 2).mean(axis=1) + 1e-6)
    f[:, 8] = ((x - mxv)[:, :-1] * (x - mxv)[:, 1:] < 0).mean(axis=1)
    num = (r[:, :-1] * r[:, 1:]).sum(axis=1)
    f[:, 9] = num / ((r * r).sum(axis=1) + 1e-9)
    f[:, 10] = np.abs(np.diff(x, axis=1)).max(axis=1)
    f[:, 11] = f11
    return f


def main():
    json.load(open(sys.argv[1]))
    B = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    f = features(B)
    mu, sd = f.mean(axis=0), f.std(axis=0)
    sd[sd == 0] = 1.0
    z = (f - mu) / sd
    n = len(y)
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
        gw = z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # threshold sweep on the tuning split: last 20% of train rows, file order
    t0 = (n * 4) // 5
    s = z[t0:] @ w + b
    yt = y[t0:]
    order = np.argsort(s, kind="stable")
    ss, yy = s[order], yt[order]
    cands = np.concatenate([[ss[0] - 1.0], (ss[:-1] + ss[1:]) / 2.0, [ss[-1] + 1.0]])
    best_thr, best_acc = 0.0, -1.0
    for thr in cands:
        acc = ((ss > thr).astype(np.float64) == yy).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + w.astype("<f8").tobytes()
    out += struct.pack("<2d", float(b), best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* handfeat-glm: 12 hand-crafted anomaly features + logistic head with tuned threshold.
 * ./infer weights.bin in.rec N  — reads N 64-byte records, writes N 1-byte class records.
 * Weights: int32 magic 0x48414E31, int32 F; float64 mean[F], sd[F], w[F]; float64 b, thr.
 * Class 1 iff b + sum_i w_i * (f_i - mean_i)/sd_i > thr. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static void feats(const unsigned char *B, double *f) {
    double x[64], r[64], cx[65], cr[65];
    for (int i = 0; i < 64; i++) x[i] = (double)B[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < 64; i++) {
        double s = 0;
        for (int k = 0; k < 5; k++) {
            int j = i + k - 2; if (j < 0) j = 0; if (j > 63) j = 63;
            s += (k == 2 ? 6.0 : 4.0) * x[j] * (k == 2 ? 1.0 : 1.0);
        }
        /* weights 1,4,6,4,1 */
        s = 1.0 * x[i < 2 ? 0 : i - 2] + 4.0 * x[i < 1 ? 0 : i - 1] + 6.0 * x[i]
          + 4.0 * x[i > 62 ? 63 : i + 1] + 1.0 * x[i > 61 ? 63 : i + 2];
        r[i] = x[i] - s / 16.0;
    }
    cx[0] = 0.0; cr[0] = 0.0;
    for (int i = 0; i < 64; i++) { cx[i + 1] = cx[i] + x[i]; cr[i + 1] = cr[i] + r[i]; }
    double mx = 0, sabs = 0, ssq = 0;
    for (int i = 0; i < 64; i++) {
        double a = fabs(r[i]); if (a > mx) mx = a;
        sabs += a; ssq += r[i] * r[i];
    }
    f[0] = mx; f[1] = sabs / 64.0; f[2] = sqrt(ssq / 64.0);
    double b3 = 0;
    for (int t = 8; t <= 56; t++) {
        double a = (cx[t] - cx[t - 8]) / 8.0, b = (cx[t + 8] - cx[t]) / 8.0;
        if (fabs(a - b) > b3) b3 = fabs(a - b);
    }
    f[3] = b3;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    f[4] = fabs(m2 - m1) / 32.0;
    int zc = 0;
    for (int i = 0; i < 63; i++) if (r[i] * r[i + 1] < 0) zc++;
    f[5] = (double)zc / 63.0;
    double sd2 = 0;
    for (int i = 1; i < 63; i++) sd2 += fabs(x[i + 1] - 2.0 * x[i] + x[i - 1]);
    f[6] = sd2 / 62.0;
    double mv = 0;
    for (int i = 0; i < 64; i++) mv += x[i]; mv /= 64.0;
    double vx = 0;
    for (int i = 0; i < 64; i++) { double t = x[i] - mv; vx += t * t; }
    vx /= 64.0;
    f[7] = (ssq / 64.0) / (vx + 1e-6);
    int zc2 = 0;
    for (int i = 0; i < 63; i++) if ((x[i] - mv) * (x[i + 1] - mv) < 0) zc2++;
    f[8] = (double)zc2 / 63.0;
    double num = 0;
    for (int i = 0; i < 63; i++) num += r[i] * r[i + 1];
    f[9] = num / (ssq + 1e-9);
    double bd = 0;
    for (int i = 0; i < 63; i++) { double a = fabs(x[i + 1] - x[i]); if (a > bd) bd = a; }
    f[10] = bd;
    double b11 = 0;
    for (int t = 0; t <= 56; t++) {
        double a = fabs((cr[t + 8] - cr[t]) / 8.0);
        if (a > b11) b11 = a;
    }
    f[11] = b11;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, F;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != (int32_t)0x48414E31 || F < 1 || F > 1024 ||
        nw != 8L + 24L * F + 16L) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *p8 = wb + 8;
    double mean[1024], sd[1024], w[1024], b, thr;
    memcpy(mean, p8, 8L * F); memcpy(sd, p8 + 8L * F, 8L * F);
    memcpy(w, p8 + 16L * F, 8L * F);
    memcpy(&b, p8 + 24L * F, 8); memcpy(&thr, p8 + 24L * F + 8, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[12];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, f);
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * (f[j] - mean[j]) / sd[j];
        unsigned char out = s > thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```