```hypothesis
Family: label-anofeat — a logistic regression over 12 hand-crafted robust residual features computed from the raw 64-byte window (max/mean/std of first and second differences, fraction of large jumps, window std, max deviation from the window median, first-half vs second-half mean shift, zero-crossing rate, kurtosis, and a spike-salience ratio).

Why it should win: normal windows are smooth quantized sinusoids, while all three injected anomaly types (spike, level shift, frequency change) manifest directly as large first/second differences, a half-window mean offset, extra zero crossings, or heavy tails. A per-byte linear/MLP table (label-linear) must synthesize these temporal-difference statistics implicitly from per-position lookups, which is hard; explicit features expose them linearly, so a tiny classifier trained with class weighting plus a threshold tuned on the card's tuning split should beat label-linear at far lower per-item cost (O(d) adds, no 256-entry table walks).

What would show it fails: if tuned dev accuracy does not exceed the label-linear dev accuracy (or the majority floor), the anomaly signatures are not captured by these features and the family should be dropped.
```

```python
"""label-anofeat: logistic regression over robust temporal-residual features for 64-byte
anomaly windows. Deterministic (seed 1), numpy only, single thread, seconds of runtime.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x414E4631, int32 F; float32 mu[F], sd[F], w[F], b, thr.
Decision: class 1 iff (f - mu)/sd . w + b >= thr; thr tuned on the tuning split
(last 20% of train.in, file order), then the model is retrained on all of train."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def featurize(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    a1 = np.abs(d1)
    m = x.mean(1, keepdims=True)
    sd = x.std(1)
    kurt = ((x - m) ** 4).mean(1) / (sd ** 4 + 1e-12) - 3.0
    return np.stack([
        a1.max(1),
        a1.mean(1),
        d1.std(1),
        (a1 > 1.5).mean(1),
        np.abs(d2).max(1),
        np.abs(d2).mean(1),
        sd,
        np.abs(x - np.median(x, 1, keepdims=True)).max(1),
        np.abs(x[:, 32:].mean(1) - x[:, :32].mean(1)),
        ((x[:, 1:] - m) * (x[:, :-1] - m) < 0).mean(1),
        kurt,
        a1.max(1) / (a1.mean(1) + 0.1),
    ], axis=1)


def fit(F, y):
    n, k = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    npos = max(int((y == 1).sum()), 1)
    cw = np.where(y == 1, (n - npos) / npos, 1.0)
    w = np.zeros(k)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * cw / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    n_tune = n - (n * 4) // 5
    n_fit = n - n_tune

    # 1) fit on the first 80%, tune the decision threshold on the tuning split only
    F = featurize(Xb)
    mu, sd, w, b = fit(F[:n_fit], y[:n_fit])
    s_tune = ((F[n_fit:] - mu) / sd) @ w + b
    cands = np.unique(s_tune)
    cands = np.concatenate([cands, [s_tune.max() + 1.0]])
    best_thr, best_acc = cands[0], -1.0
    for thr in cands:
        acc = ((s_tune >= thr).astype(np.int64) == y[n_fit:].astype(np.int64)).mean()
        if acc > best_acc or (acc == best_acc and thr > best_thr):
            best_acc, best_thr = acc, thr

    # 2) retrain on all of train with the tuned threshold
    mu, sd, w, b = fit(F, y)
    out = struct.pack("<ii", MAGIC, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<ff", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features are computed in double, mirroring train.py exactly.
 * Weights: int32 magic 0x414E4631, int32 F; float32 mu[F], sd[F], w[F], b, thr.
 * Output record: one byte, 1 iff score >= thr. */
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (F < 1 || F > 1024 || nw != 8L + 4L * (3L * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float b, thr;
    memcpy(&b, w + F, 4); memcpy(&thr, w + F + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        double v[64], sx = 0.0;
        for (int t = 0; t < 64; t++) { v[t] = xi[t] * (8.0 / 255.0) - 4.0; sx += v[t]; }
        double mx = sx / 64.0;
        double a1max = 0.0, a1sum = 0.0, d1s2 = 0.0, d1s = 0.0, d2max = 0.0, d2asum = 0.0;
        double dev = 0.0, zc = 0.0, m4 = 0.0, ss = 0.0;
        int nbig = 0;
        for (int t = 0; t < 63; t++) {
            double d1 = v[t + 1] - v[t], a = d1 > 0 ? d1 : -d1;
            if (a > a1max) a1max = a;
            a1sum += a; d1s += d1; d1s2 += d1 * d1;
            if (a > 1.5) nbig++;
            zc += ((v[t + 1] - mx) * (v[t] - mx) < 0.0) ? 1.0 : 0.0;
        }
        for (int t = 0; t < 62; t++) {
            double d2 = v[t + 2] - 2.0 * v[t + 1] + v[t], a = d2 > 0 ? d2 : -d2;
            if (a > d2max) d2max = a;
            d2asum += a;
        }
        for (int t = 0; t < 64; t++) {
            double e = v[t] - mx;
            double ae = e > 0 ? e : -e;
            if (ae > dev) dev = ae;
            ss += e * e; m4 += e * e * e * e;
        }
        double sdw = 0, half = 0;
        sdw = ss / 64.0; sdw = sdw > 0 ? sqrt(sdw) : 0.0;
        double sh = 0.0, sf = 0.0;
        for (int t = 32; t < 64; t++) sh += v[t];
        for (int t = 0; t < 32; t++) sf += v[t];
        half = sh / 32.0 - sf / 32.0; half = half > 0 ? half : -half;
        double med, sorted[64];
        memcpy(sorted, v, sizeof(sorted));
        qsort(sorted, 64, sizeof(double), cmp_dbl);
        med = 0.5 * (sorted[31] + sorted[32]);
        double f[12];
        f[0] = a1max;
        f[1] = a1sum / 63.0;
        f[2] = sqrt(d1s2 / 63.0 - (d1s / 63.0) * (d1s / 63.0));
        f[3] = (double)nbig / 63.0;
        f[4] = d2max;
        f[5] = d2asum / 62.0;
        f[6] = sdw;
        f[7] = dev > (v[0] < 0 ? -v[0] : v[0]) || 1 ? 0 : 0; /* placeholder replaced below */
        f[7] = 0.0;
        { double dm = v[0] - med; dm = dm > 0 ? dm : -dm; if (dm > f[7]) f[7] = dm; }
        for (int t = 0; t < 64; t++) {
            double dm = v[t] - med; dm = dm > 0 ? dm : -dm;
            if (dm > f[7]) f[7] = dm;
        }
        f[8] = half;
        f[9] = zc / 63.0;
        f[10] = sdw > 0 ? m4 / 64.0 / (sdw * sdw * sdw * sdw) - 3.0 : -3.0;
        f[11] = a1max / (a1sum / 63.0 + 0.1);
        double s = (double)b;
        for (int j = 0; j < F && j < 12; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] != 0.0f ? (double)sd[j] : 1.0);
            s += (double)w[j] * z;
        }
        unsigned char out = ((float)s >= thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```