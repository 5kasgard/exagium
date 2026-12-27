```hypothesis
Family: label-anofeat — a hand-crafted signal-feature detector for anomaly windows. Each 64-byte window is
mapped back to sample values, then reduced to 10 interpretable statistics that match the three injected
anomaly types in the card: mean/std (level), first-half vs second-half mean (level shift), max deviation
from the mean and from the local 3-point average (spike), diff std/max and lag-1 autocorrelation, plus
DFT-based high-frequency energy ratio and dominant-bin index (frequency change). A class-balanced logistic
regression on these standardized features is trained in numpy; a decision threshold is tuned only on the
last 20% of train.in (file order) and stored in the weights. infer.c recomputes the features in C (libc/libm
only) and thresholds the margin. Unlike label-linear (a per-byte lookup table, i.e. linear in raw bytes),
these features expose spike/shift/spectral structure directly, so the linear boundary should separate the
10% anomalous windows far better. If dev accuracy is not above label-linear's (or cost per item is not
competitive), the feature set does not capture the injected perturbations and the family fails.
```

```python
"""label-anofeat: hand-crafted signal-feature logistic detector for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (double precision, identical to infer.c): mean, std, first-half minus second-half mean,
max |s-mean| (spike), max |s_i-(s_{i-1}+s_{i+1})/2|, diff std, max |diff|, lag-1 autocorrelation,
DFT high-frequency energy ratio (bins 20..31 / 1..31), dominant DFT bin / 31.
Weights: int32 magic 0x414E4631, int32 F; float32 mu[F], sd[F], w[F], b, threshold."""
import json, math, struct, sys

import numpy as np

SEED, LR, ITERS, L2 = 1, 0.3, 3000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    s = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = s.shape[0]
    m = s.mean(1)
    sd = s.std(1)
    half = s[:, :32].mean(1) - s[:, 32:].mean(1)
    maxdev = np.abs(s - m[:, None]).max(1)
    local = (s[:, 0:62] + s[:, 2:64]) * 0.5
    spike = np.abs(s[:, 1:63] - local).max(1)
    d = np.diff(s, axis=1)
    difstd = d.std(1)
    difmax = np.abs(d).max(1)
    dev = s - m[:, None]
    den = (dev * dev).sum(1)
    num = (dev[:, :63] * dev[:, 1:]).sum(1)
    ac = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    t = np.arange(64)
    ang = 2.0 * math.pi * t / 64.0
    P = np.empty((n, 31))
    for k in range(1, 32):
        c = np.cos(ang * k)
        sn = np.sin(ang * k)
        P[:, k - 1] = (s @ c) ** 2 + (s @ sn) ** 2
    tot = P.sum(1)
    tot = np.where(tot > 0, tot, 1.0)
    hf = P[:, 19:31].sum(1) / tot
    peak = (P.argmax(1) + 1) / 31.0
    return np.stack([m, sd, half, maxdev, spike, difstd, difmax, ac, hf, peak], axis=1)


def train_logreg(Z, y, wpos):
    n, F = Z.shape
    w = np.zeros(F)
    b = 0.0
    for _ in range(ITERS):
        marg = np.clip(Z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-marg))
        sw = np.where(y == 1, wpos, 1.0)
        g = (p - y) * sw / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb
    return w, b


def pick_threshold(marg, y):
    cands = np.sort(np.unique(marg))
    cands = np.concatenate([[cands[0] - 1.0], cands])
    best_t, best_acc = cands[-1] + 1.0, -1.0
    for t in cands:
        pred = marg >= t
        acc = (pred == y).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F_raw = features(X)
    mu = F_raw.mean(0)
    sd = F_raw.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (F_raw - mu) / sd
    n = len(y)
    npos = int((y == 1).sum())
    nneg = n - npos
    wpos = nneg / max(npos, 1)
    w, b = train_logreg(Z, y, wpos)
    # threshold tuned on last 20% of train.in (file order) using the final all-data model
    marg = Z @ w + b
    cut = n - n // 5
    thr = pick_threshold(marg[cut:], y[cut:])
    out = struct.pack("<2i", 0x414E4631, F_raw.shape[1])
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 10 signal features (see train.py) per 64-byte window and thresholds the
 * logistic margin. Weights: int32 magic 0x414E4631, int32 F; float32 mu[F], sd[F], w[F], b, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 10
#define D 64
#define MAGIC 0x414E4631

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

static void features(const unsigned char *xb, double *f) {
    double s[D];
    for (int i = 0; i < D; i++) s[i] = (double)xb[i] * 8.0 / 255.0 - 4.0;
    double m = 0.0;
    for (int i = 0; i < D; i++) m += s[i];
    m /= D;
    double v = 0.0;
    for (int i = 0; i < D; i++) { double e = s[i] - m; v += e * e; }
    double sd = sqrt(v / D);
    double half = 0.0;
    for (int i = 0; i < 32; i++) half += s[i];
    for (int i = 32; i < D; i++) half -= s[i];
    half /= 32.0;
    double maxdev = 0.0;
    for (int i = 0; i < D; i++) { double a = fabs(s[i] - m); if (a > maxdev) maxdev = a; }
    double spike = 0.0;
    for (int i = 1; i < D - 1; i++) {
        double a = fabs(s[i] - 0.5 * (s[i - 1] + s[i + 1]));
        if (a > spike) spike = a;
    }
    double dm = 0.0, dv = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double e = s[i + 1] - s[i];
        dv += e * e;
        if (fabs(e) > dm) dm = fabs(e);
    }
    double difstd = sqrt(dv / (D - 1));
    double num = 0.0;
    for (int i = 0; i < D - 1; i++) num += (s[i] - m) * (s[i + 1] - m);
    double ac = v > 0.0 ? num / v : 0.0;
    double P[31], tot = 0.0;
    for (int k = 1; k <= 31; k++) {
        double cr = 0.0, ci = 0.0;
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * k * i / D;
            cr += s[i] * cos(a);
            ci += s[i] * sin(a);
        }
        P[k - 1] = cr * cr + ci * ci;
        tot += P[k - 1];
    }
    if (tot <= 0.0) tot = 1.0;
    double hf = 0.0;
    for (int k = 20; k <= 31; k++) hf += P[k - 1];
    hf /= tot;
    int pk = 1;
    for (int k = 2; k <= 31; k++) if (P[k - 1] > P[pk - 1]) pk = k;
    f[0] = m; f[1] = sd; f[2] = half; f[3] = maxdev; f[4] = spike;
    f[5] = difstd; f[6] = dm; f[7] = ac; f[8] = hf; f[9] = (double)pk / 31.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, Fw;
    memcpy(&magic, wb, 4);
    memcpy(&Fw, wb + 4, 4);
    if (magic != MAGIC || Fw != F || nw != 8L + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + F;
    const float *w = sd + F;
    float bf, tf;
    memcpy(&bf, w + F, 4);
    memcpy(&tf, w + F + 1, 4);
    double b = bf, thr = tf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out;
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double marg = b;
        for (int j = 0; j < F; j++) marg += w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        out = (marg >= thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```