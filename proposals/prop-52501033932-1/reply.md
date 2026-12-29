```hypothesis
Family: sinfeat-ridge — robust single-tone harmonic features + calibrated logistic head.
Each 64-sample window is summarized by 20 cheap physical features: mean, slope, std,
Goertzel amplitudes at the 10 integer frequencies (catches frequency changes), max
successive jump (catches spikes), max 8-sample moving-mean deviation (catches level
shifts), and residual statistics after removing the dominant tone (spike/shape
detector). All scale-normalized by per-window std, so the byte quantization is not
an issue. The head is a small L2 logistic regression trained with class weights,
plus a decision threshold tuned on the tuning split only.
Why it should win: the three anomaly types in the card are exactly spike / level
shift / spectrum change, and each maps to one dedicated feature group, so a linear
separator on these features should approach the 0.986 feat front at ~100x lower
inference cost than feat-mlp (Goertzel recurrence is ~2.5k ops/window).
Falsified if dev accuracy stays below ~0.97 (label-linear level) — then the tone
model is too rigid for the generator and features are missing the anomalies.
```

```python
"""sinfeat-ridge: harmonic + residual statistical features, logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Weights: magic 'SINF', int32 d, int32 D, float32 mu[D], sd[D], w[D], b (threshold folded in)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

KMAX, SEG, SEED = 10, 8, 1
STEPS, LR, L2 = 800, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xd = X.astype(np.float64)
    n, d = Xd.shape
    t = (np.arange(d) - (d - 1) / 2.0) / ((d - 1) / 2.0)
    t2 = (t * t).sum()
    mean = Xd.mean(1)
    xc = Xd - mean[:, None]
    slope = (xc * t).sum(1) / t2
    std = Xd.std(1) + 1e-9
    ang = 2 * np.pi * np.arange(d)[None, :] * np.arange(1, KMAX + 1)[:, None] / d
    cs, sn = np.cos(ang), np.sin(ang)
    a = (xc[:, None, :] * cs).sum(2) * 2.0 / d          # n x K
    b = (xc[:, None, :] * sn).sum(2) * 2.0 / d
    amp = np.hypot(a, b)
    dom = amp.argmax(1)
    adom = amp[np.arange(n), dom]
    r = xc - slope[:, None] * t \
        - a[np.arange(n), dom][:, None] * cs[dom] \
        - b[np.arange(n), dom][:, None] * sn[dom]
    rstd = r.std(1) + 1e-9
    jump = np.abs(np.diff(Xd, axis=1)).max(1)
    c = np.cumsum(np.hstack([np.zeros((n, 1)), Xd]), axis=1)
    mv = (c[:, SEG:] - c[:, :-SEG]) / SEG
    dev = np.abs(mv - mean[:, None]).max(1)
    rng = Xd.max(1) - Xd.min(1)
    eratio = adom * adom / ((amp * amp).sum(1) + 1e-18)
    F = np.column_stack([
        mean, slope, std,
        amp / std[:, None],
        jump / std, dev / std,
        np.abs(r).max(1) / rstd, r.std(1) / std,
        (dom + 1.0) / KMAX, eratio, rng / std,
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    F = feats(X)
    D = F.shape[1]
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = ((F - mu) / sd).astype(np.float64)
    pos = y == 1
    cw = np.where(pos, n / (2.0 * max(pos.sum(), 1)), n / (2.0 * max(n - pos.sum(), 1)))
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, D)
    bias = 0.0
    mw = np.zeros(D); vw = np.zeros(D); mb = 0.0; vb = 0.0
    for step in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + bias)))
        gw = ((p - y) * cw) @ Z / n + L2 * w
        gb = ((p - y) * cw).sum() / n
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** step)) / (np.sqrt(vw / (1 - 0.999 ** step)) + 1e-8)
        bias -= LR * (mb / (1 - 0.9 ** step)) / (np.sqrt(vb / (1 - 0.999 ** step)) + 1e-8)
    # threshold delta tuned on the tuning split (last 20% of train.in, file order)
    ns = int(n * 0.8)
    logit_t = Z[ns:] @ w + bias
    yt = y[ns:]
    best_d, best_acc = 0.0, -1.0
    for delta in np.arange(-0.5, 0.5001, 0.01):
        acc = ((logit_t + delta > 0).astype(np.int64) == yt).mean()
        if acc > best_acc:
            best_acc, best_d = acc, float(delta)
    bias += best_d
    out = b"SINF" + struct.pack("<2i", d, D)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* sinfeat-ridge inference: ./infer weights.bin in.rec N
 * Recomputes the 20 harmonic/residual features per window and applies a linear
 * head. Output: one byte per record, the class (threshold folded into bias). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 20
#define KMAX 10
#define SEG 8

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
    if (nw < 12 || memcmp(wb, "SINF", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, Dw;
    memcpy(&d, wb + 4, 4); memcpy(&Dw, wb + 8, 4);
    if (d < 1 || Dw != D || nw != 12 + 4L * (3 * D + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + D, *w = sd + D;
    float bias; memcpy(&bias, w + D, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * (d > 0 ? d : 1));
    double *xc = malloc(sizeof(double) * (d > 0 ? d : 1));
    double amp[KMAX], coef[KMAX];
    double half = (d - 1) / 2.0;
    for (int k = 0; k < KMAX; k++) coef[k] = 2.0 * cos(2.0 * M_PI * (k + 1) / d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0, m2 = 0, sxy = 0, t2 = 0;
        for (int j = 0; j < d; j++) { xs[j] = (double)xi[j]; mean += xs[j]; }
        mean /= d;
        for (int j = 0; j < d; j++) {
            xc[j] = xs[j] - mean;
            m2 += xc[j] * xc[j];
            double t = (j - half) / half;
            sxy += xc[j] * t; t2 += t * t;
        }
        double std = sqrt(m2 / d) + 1e-9;
        double slope = sxy / t2;
        for (int kk = 0; kk < KMAX; kk++) {
            double s1 = 0, s2 = 0;
            for (int j = 0; j < d; j++) {
                double s = xc[j] + coef[kk] * s1 - s2;
                s2 = s1; s1 = s;
            }
            double pw = s1 * s1 + s2 * s2 - coef[kk] * s1 * s2;
            if (pw < 0) pw = 0;
            amp[kk] = 2.0 * sqrt(pw) / d;
        }
        int dom = 0;
        for (int kk = 1; kk < KMAX; kk++) if (amp[kk] > amp[dom]) dom = kk;
        double om = 2.0 * M_PI * (dom + 1) / d, a = 0, b = 0;
        for (int j = 0; j < d; j++) {
            a += xc[j] * cos(om * j);
            b += xc[j] * sin(om * j);
        }
        a *= 2.0 / d; b *= 2.0 / d;
        double rmax = 0, r2 = 0, jump = 0, dev = 0, mn = xs[0], mx = xs[0];
        double run = 0, best = 0;
        double csd = cos(om), snd = sin(om), cr = 1.0, sr = 0.0; /* cos(om*j), sin(om*j) */
        for (int j = 0; j < d; j++) {
            double r = xc[j] - slope * ((j - half) / half) - a * cr - b * sr;
            if (r < 0) r = -r;
            if (r > rmax) rmax = r;
            r2 += r * r;
            if (j) {
                double dj = xs[j] - xs[j - 1];
                if (dj < 0) dj = -dj;
                if (dj > jump) jump = dj;
            }
            if (xs[j] < mn) mn = xs[j];
            if (xs[j] > mx) mx = xs[j];
            run += xs[j];
            if (j >= SEG) run -= xs[j - SEG];
            if (j >= SEG - 1) {
                double dv = run / SEG - mean;
                if (dv < 0) dv = -dv;
                if (dv > best) best = dv;
            }
            double ncr = cr * csd - sr * snd, nsr = sr * csd + cr * snd;
            cr = ncr; sr = nsr;
        }
        double rstd = sqrt(r2 / d) + 1e-9;
        double sum2 = 0;
        for (int kk = 0; kk < KMAX; kk++) sum2 += amp[kk] * amp[kk];
        double f[D];
        f[0] = mean; f[1] = slope; f[2] = std;
        for (int kk = 0; kk < KMAX; kk++) f[3 + kk] = amp[kk] / std;
        f[13] = jump / std;
        f[14] = best / std;
        f[15] = rmax / rstd;
        f[16] = sqrt(r2 / d) / std;
        f[17] = (dom + 1.0) / KMAX;
        f[18] = amp[dom] * amp[dom] / (sum2 + 1e-18);
        f[19] = (mx - mn) / std;
        double s = bias;
        for (int j = 0; j < D; j++) s += w[j] * (float)((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0f ? 1 : 0;
        putchar(out);
    }
    return 0;
}
```