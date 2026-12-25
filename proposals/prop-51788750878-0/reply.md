```hypothesis
Family: label-anofeat — handcrafted time-series anomaly features (mean, std, max/mean |first diff|, max |second diff|, max residual vs moving-mean-3 and median-5, linear-trend slope, max residual vs linear fit, half-vs-half mean shift, fraction of >3-sd points, range) fed to a weighted logistic regression with a train-tuned decision threshold, all computed in float64 identically in Python and C.
Why: injected anomalies (spikes +−8 sd, level shifts +6 sd, frequency changes) are exactly what these statistics respond to; a linear model on 64 raw z-scored bytes (label-linear) must learn temporal shape from scratch, while these features expose it directly, so dev accuracy should exceed the linear baseline at a much lower per-item cost (12 features vs 64×C table lookups).
Disproof: if dev accuracy of anofeat ≤ label-linear (or ≤ the 0.895 majority floor) after tuning only on the card's tuning split, the feature set does not capture the injected anomaly modes and the family fails.
```

```python
"""label-anofeat: handcrafted anomaly features + weighted logistic regression for the
anomaly card (64-sample windows, byte-quantized).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Weights: int32 magic 0x31464E41, int32 F; float32 mu[F], sd[F], W[F], b, thr.
infer.c recomputes the same features in double, z-scores, scores, and thresholds."""
import json, struct, sys

import numpy as np

SEED = 1
LAM = 1e-3          # ridge on standardized features
NEWTON_ITERS = 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    denom = (t * t).sum()
    mu = X.mean(axis=1)
    sd = X.std(axis=1)
    sdg = np.where(sd > 0, sd, 1.0)
    cols = [mu, sd]
    d1 = np.diff(X, axis=1)
    cols += [np.abs(d1).max(axis=1), np.abs(d1).mean(axis=1)]
    d2 = np.diff(X, 2, axis=1)
    cols.append(np.abs(d2).max(axis=1))
    m3 = (X[:, :-2] + X[:, 1:-1] + X[:, 2:]) / 3.0
    cols.append(np.abs(X[:, 1:-1] - m3).max(axis=1))
    stack = np.stack([X[:, j:j + d - 4] for j in range(5)], axis=0)
    med5 = np.sort(stack, axis=0)[2]           # lower median of 5
    cols.append(np.abs(X[:, 2:-2] - med5).max(axis=1))
    slope = ((X - mu[:, None]) * t).sum(axis=1) / denom
    cols.append(slope)
    resid = X - mu[:, None] - slope[:, None] * t
    cols.append(np.abs(resid).max(axis=1))
    h = d // 2
    cols.append(X[:, h:].mean(axis=1) - X[:, :h].mean(axis=1))
    cols.append((np.abs(X - mu[:, None]) > 3.0 * sdg[:, None]).mean(axis=1))
    cols.append(X.max(axis=1) - X.min(axis=1))
    return np.stack(cols, axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read (fixed-size byte items assumed)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu_f = F.mean(axis=0)
    sd_f = F.std(axis=0)
    sd_f = np.where(sd_f > 0, sd_f, 1.0)
    Z = np.concatenate([(F - mu_f) / sd_f, np.ones((len(F), 1))], axis=1)

    # class-balanced weights (10% positives)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    sw = np.where(y == 1, len(y) / (2.0 * n_pos), len(y) / (2.0 * n_neg))
    S = sw.sum()

    w = np.zeros(Z.shape[1])
    for _ in range(NEWTON_ITERS):
        s = np.clip(Z @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-s))
        g = (Z.T @ (sw * (p - y))) / S + LAM * w
        r = sw * p * (1.0 - p)
        Hm = (Z.T * r) @ Z / S + LAM * np.eye(Z.shape[1])
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break

    scores = Z @ w[:-1] + w[-1]
    order = np.argsort(scores, kind="stable")
    ss = scores[order]
    yy = y[order].astype(np.float64)
    # candidate thresholds: midpoints between consecutive distinct scores
    uniq = np.unique(ss)
    if len(uniq) > 1:
        thr_grid = (uniq[:-1] + uniq[1:]) / 2.0
    else:
        thr_grid = np.array([0.0])
    accs = []
    for th in thr_grid:
        pred = (scores > th).astype(np.float64)
        accs.append(((pred == y.astype(np.float64))).mean())
    accs = np.array(accs)
    best = accs.max()
    ties = np.flatnonzero(accs == best)
    thr = float(thr_grid[ties[len(ties) // 2]])  # middle of the tie region

    out = struct.pack("<2i", 0x31464E41, F.shape[1])
    out += mu_f.astype("<f4").tobytes()
    out += sd_f.astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes()
    out += np.array([w[-1], thr], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 12 handcrafted anomaly features per 64-byte window (double math,
 * matching train.py), z-scores with stored stats, thresholds the linear score.
 * Weights: int32 magic 0x31464E41, int32 F; float32 mu[F], sd[F], W[F], b, thr. */
#include <math.h>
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

#define D 64
#define TF 12

static void features(const unsigned char *xb, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = (double)xb[i];
    double sum = 0.0;
    for (int i = 0; i < D; i++) sum += x[i];
    double mu = sum / D;
    double ss = 0.0;
    for (int i = 0; i < D; i++) { double dv = x[i] - mu; ss += dv * dv; }
    double sd = sqrt(ss / D);
    double sdg = sd > 0 ? sd : 1.0;
    f[0] = mu; f[1] = sd;
    double m1 = 0.0, mx1 = 0.0, mx2 = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(x[i + 1] - x[i]);
        m1 += a; if (a > mx1) mx1 = a;
    }
    f[2] = mx1; f[3] = m1 / (D - 1);
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (a > mx2) mx2 = a;
    }
    f[4] = mx2;
    double mxm = 0.0;
    for (int i = 1; i < D - 1; i++) {
        double m = (x[i - 1] + x[i] + x[i + 1]) / 3.0;
        double a = fabs(x[i] - m);
        if (a > mxm) mxm = a;
    }
    f[5] = mxm;
    double mxmed = 0.0;
    for (int i = 2; i < D - 2; i++) {
        double v[5] = {x[i - 2], x[i - 1], x[i], x[i + 1], x[i + 2]};
        for (int a = 1; a < 5; a++) { double t = v[a]; int b = a - 1;
            while (b >= 0 && v[b] > t) { v[b + 1] = v[b]; b--; }
            v[b + 1] = t; }
        double a2 = fabs(x[i] - v[2]);
        if (a2 > mxmed) mxmed = a2;
    }
    f[6] = mxmed;
    /* linear fit: t centered at 31.5, sum t^2 = (D^3-D)/12 = 21840 */
    double slope = 0.0;
    for (int i = 0; i < D; i++) slope += (i - 31.5) * (x[i] - mu);
    slope /= 21840.0;
    f[7] = slope;
    double mxr = 0.0;
    for (int i = 0; i < D; i++) {
        double r = fabs(x[i] - mu - slope * (i - 31.5));
        if (r > mxr) mxr = r;
    }
    f[8] = mxr;
    double sh = 0.0, fh = 0.0;
    for (int i = 0; i < 32; i++) { sh += x[i]; fh += x[i + 32]; }
    f[9] = fh / 32.0 - sh / 32.0;
    int cnt = 0;
    double mn = x[0], mx = x[0];
    for (int i = 0; i < D; i++) {
        if (fabs(x[i] - mu) > 3.0 * sdg) cnt++;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    f[10] = (double)cnt / D;
    f[11] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)(wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24);
    int32_t Fv = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    if (magic != 0x31464E41 || Fv != TF || nw != 8 + 4L * (3 * TF + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu_f = (const float *)(wb + 8);
    const float *sd_f = mu_f + TF;
    const float *W = sd_f + TF;
    const float b = (sd_f + 2 * TF)[0];
    const float thr = (sd_f + 2 * TF)[1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[TF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s = b;
        for (int j = 0; j < TF; j++) s += W[j] * ((f[j] - (double)mu_f[j]) / (double)sd_f[j]);
        unsigned char out = s > (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```