```hypothesis
Family: label-statwin — 17 hand-crafted window statistics (robust z-scores, max/mean |first diff|, max |second diff|,
level-shift scan, high/low frequency energy ratio, lag-1 autocorrelation, quadratic-fit residual, skew, kurtosis,
halved-second-diff std ratio, prefix-mean deviation, running-median-7 residual), standardized, fed to a 24-unit ReLU
MLP trained with class-weighted Adam. Anomalies here are local spikes, level shifts, or frequency changes, which these
statistics isolate directly, so a tiny model on them should beat raw-byte linear tables (0.9595) and approach the
feature-MLP front (0.98) at a few thousand instructions per item. A decision threshold tuned only on the card's
tuning split (last 20% of train.in) handles the 9.5% class imbalance. Result that would show failure: dev accuracy
<= 0.96 or cost comparable to feat-mlp; the features would then not separate the injected anomaly types.
```

```python
"""label-statwin: window-statistics features + small weighted MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Threshold tuned on the last 20% of train.in (file order); final model trained on all of train.
Weights: int32 magic 0x53544131, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C], thr_logit."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, H, LR, L2, BATCH, MAX_EPOCHS = 1, 24, 3e-3, 1e-4, 64, 150
POS_W, MAGIC = 2.0, 0x53544131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    t = np.arange(d, dtype=np.float64)
    m = x.mean(1)
    s = np.sqrt(x.var(1)) + 1e-12
    z = (x - m[:, None]) / s[:, None]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    a1 = np.abs(d1)
    cols = [
        m, s,
        a1.max(1) / s,
        a1.mean(1) / s,
        np.abs(d2).max(1) / s,
        z.max(1), -z.min(1),
        (np.abs(z) > 3).sum(1) / d,
    ]
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    idx = np.arange(8, 57)
    mL = cs[:, idx - 1] / idx
    mR = (tot[:, None] - cs[:, idx - 1]) / (d - idx)
    cols.append(np.abs(mL - mR).max(1) / s)
    cols.append(a1[:, 32:].mean(1) / (a1[:, :31].mean(1) + 1e-12))
    dx = x - m[:, None]
    cols.append((dx[:, :-1] * dx[:, 1:]).sum(1) / ((dx * dx).sum(1) + 1e-12))
    A = np.stack([np.ones(d), t, t * t], axis=1)
    fit = (x @ np.linalg.pinv(A)) @ A.T
    cols.append(np.abs(x - fit).max(1) / s)
    cols.append((z ** 3).mean(1))
    cols.append((z ** 4).mean(1) - 3.0)
    s1 = d2[:, :31].std(1)
    s2 = d2[:, 31:].std(1)
    cols.append(s2 / (s1 + 1e-12))
    cs2 = np.cumsum(x * x, axis=1)
    best = np.zeros(n)
    for L in range(8, d):
        Ln = L + 1
        pm = cs[:, L] / Ln
        ps = np.sqrt(np.maximum(cs2[:, L] / Ln - pm * pm, 0.0))
        best = np.maximum(best, np.abs(x[:, L] - pm) / (ps + 1e-12))
    cols.append(best)
    med = np.median(sliding_window_view(x, 7, axis=1), axis=2)
    cols.append(np.abs(x[:, 3:-3] - med).max(1) / s)
    return np.stack(cols, axis=1)


def train_mlp(F, y, rng):
    n, k = F.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    sw = np.where(y == 1, POS_W, 1.0)
    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z0, yy, w = F[idx], y[idx], sw[idx]
            a = z0 @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * w[:, None] / w.sum()).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z0.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def probs(F, params):
    h = np.maximum(F @ params[0] + params[1], 0)
    lo = h @ params[2] + params[3]
    lo = lo - lo.max(1, keepdims=True)
    P = np.exp(lo)
    return P / P.sum(1, keepdims=True)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-8] = 1.0
    Fs = ((F - mu) / sd).astype(np.float32)
    nt = int(len(Fs) * 0.8)
    rng = np.random.default_rng(SEED)
    tune_params = train_mlp(Fs[:nt], y[:nt], rng)
    p1 = probs(Fs[nt:], tune_params)[:, 1]
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.01, 1.0, 0.01):
        acc = ((p1 > thr).astype(np.int64) == y[nt:]).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    params = train_mlp(Fs, y, rng)
    W1, b1, W2, b2 = params
    k = Fs.shape[1]
    tl = math.log(best_thr / (1.0 - best_thr))
    out = struct.pack("<4i", MAGIC, k, H, 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += struct.pack("<f", tl)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statwin infer: ./infer weights.bin in.rec N
 * Recomputes the 17 window statistics per 64-byte record in double, runs the MLP,
 * predicts class 1 iff logit1 - logit0 > thr_logit. Exit 3 on bad weights/input. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 17
#define MAGIC 0x53544131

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static void solve3(double A[3][4], double *out) {
    for (int i = 0; i < 3; i++) {
        int p = i;
        for (int r = i + 1; r < 3; r++) if (fabs(A[r][i]) > fabs(A[p][i])) p = r;
        if (p != i) for (int c = i; c < 4; c++) { double t = A[i][c]; A[i][c] = A[p][c]; A[p][c] = t; }
        for (int r = 0; r < 3; r++) if (r != i) {
            double f = A[r][i] / A[i][i];
            for (int c = i; c < 4; c++) A[r][c] -= f * A[i][c];
        }
    }
    for (int i = 0; i < 3; i++) out[i] = A[i][3] / A[i][i];
}

static void features(const unsigned char *rec, const double *mu, const double *sd, double *f) {
    double x[D], psum[D + 1], psum2[D + 1], ad1[D - 1], ad2[D - 2];
    double sum = 0, sumsq = 0, S[5] = {0, 0, 0, 0, 0}, b[3] = {0, 0, 0};
    for (int i = 0; i < D; i++) {
        x[i] = (double)rec[i];
        sum += x[i]; sumsq += x[i] * x[i];
        double tp = 1.0;
        for (int k = 0; k < 5; k++) { S[k] += tp; if (k < 3) b[k] += x[i] * tp; tp *= i; }
    }
    double m = sum / D;
    double var = sumsq / D - m * m; if (var < 0) var = 0;
    double s = sqrt(var) + 1e-12;
    double zmax = -1e30, zmin = 1e30, sk = 0, ku = 0;
    int cnt3 = 0;
    for (int i = 0; i < D; i++) {
        double z = (x[i] - m) / s;
        if (z > zmax) zmax = z;
        if (z < zmin) zmin = z;
        if (fabs(z) > 3) cnt3++;
        sk += z * z * z; ku += z * z * z * z;
    }
    for (int j = 0; j < D - 1; j++) ad1[j] = fabs(x[j + 1] - x[j]);
    for (int j = 0; j < D - 2; j++) ad2[j] = fabs(x[j + 2] - 2 * x[j + 1] + x[j]);
    double mx1 = 0, sm1 = 0, mx2 = 0, ha = 0, hb = 0;
    for (int j = 0; j < D - 1; j++) { if (ad1[j] > mx1) mx1 = ad1[j]; sm1 += ad1[j]; if (j < 31) ha += ad1[j]; if (j >= 32) hb += ad1[j]; }
    for (int j = 0; j < D - 2; j++) if (ad2[j] > mx2) mx2 = ad2[j];
    f[0] = m; f[1] = s;
    f[2] = mx1 / s; f[3] = sm1 / (D - 1) / s; f[4] = mx2 / s;
    f[5] = zmax; f[6] = -zmin; f[7] = (double)cnt3 / D;
    /* level shift: split L = 8..56 */
    psum[0] = 0;
    for (int i = 0; i < D; i++) psum[i + 1] = psum[i] + x[i];
    double ls = 0;
    for (int L = 8; L <= 56; L++) {
        double mL = psum[L] / L, mR = (sum - psum[L]) / (D - L);
        double dv = fabs(mL - mR) / s;
        if (dv > ls) ls = dv;
    }
    f[8] = ls;
    f[9] = (hb / 31.0) / (ha / 31.0 + 1e-12);
    double num = 0, den = 0;
    for (int i = 0; i < D - 1; i++) { double a = x[i] - m, c = x[i + 1] - m; num += a * c; den += a * a; }
    f[10] = num / (den + 1e-12);
    /* quadratic least squares fit via normal equations */
    double A[3][4] = {{S[0], S[1], S[2], b[0]}, {S[1], S[2], S[3], b[1]}, {S[2], S[3], S[4], b[2]}};
    double c[3]; solve3(A, c);
    double qm = 0;
    for (int i = 0; i < D; i++) {
        double r = fabs(x[i] - (c[0] + c[1] * i + c[2] * i * i)) / s;
        if (r > qm) qm = r;
    }
    f[11] = qm;
    f[12] = sk / D; f[13] = ku / D - 3.0;
    /* second-diff std ratio, halves of 31 */
    double s1 = 0, s2 = 0, v1 = 0, v2 = 0;
    for (int j = 0; j < 31; j++) { v1 += ad2[j] * ad2[j]; v2 += ad2[31 + j] * ad2[31 + j]; }
    v1 = v1 / 31 - (s1 = 0, 0); /* placeholder replaced below */
    /* recompute properly */
    double m1 = 0, m2 = 0;
    for (int j = 0; j < 31; j++) { m1 += (x[j + 2] - 2 * x[j + 1] + x[j]); m2 += (x[33 + j] - 2 * x[32 + j] + x[31 + j]); }
    m1 /= 31.0; m2 /= 31.0;
    v1 = 0; v2 = 0;
    for (int j = 0; j < 31; j++) { double d = x[j + 2] - 2 * x[j + 1] + x[j] - m1; v1 += d * d;
        d = x[33 + j] - 2 * x[32 + j] + x[31 + j] - m2; v2 += d * d; }
    f[14] = sqrt(v2 / 31.0) / (sqrt(v1 / 31.0) + 1e-12);
    (void)s1; (void)s2;
    /* prefix deviation, L = 8..63 */
    psum2[0] = 0;
    for (int i = 0; i < D; i++) psum2[i + 1] = psum2[i] + x[i] * x[i];
    double pd = 0;
    for (int L = 8; L < D; L++) {
        double Ln = L + 1, pm = psum[L + 1] / Ln;
        double pv = psum2[L + 1] / Ln - pm * pm; if (pv < 0) pv = 0;
        double dv = fabs(x[L] - pm) / (sqrt(pv) + 1e-12);
        if (dv > pd) pd = dv;
    }
    f[15] = pd;
    /* running median (7) residual */
    double w[7], rm = 0;
    for (int i = 3; i <= D - 4; i++) {
        for (int k = 0; k < 7; k++) w[k] = x[i - 3 + k];
        qsort(w, 7, sizeof(double), cmpd);
        double dv = fabs(x[i] - w[3]) / s;
        if (dv > rm) rm = dv;
    }
    f[16] = rm;
    for (int j = 0; j < NF; j++) f[j] = (f[j] - mu[j]) / sd[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, F, H, C;
    memcpy(&mg, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != MAGIC || F != NF || H < 1 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F, *W1 = sd + F, *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    float thr; memcpy(&thr, b2 + C, 4);
    double dm[NF], a[H], sc[C];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, mu, sd, dm);
        for (int u = 0; u < H; u++) {
            double a2 = b1[u];
            for (int j = 0; j < NF; j++) a2 += dm[j] * W1[(long)j * H + u];
            a[u] = a2 > 0 ? a2 : 0;
        }
        for (int c = 0; c < C; c++) {
            double s2 = b2[c];
            for (int u = 0; u < H; u++) s2 += a[u] * W2[(long)u * C + c];
            sc[c] = s2;
        }
        unsigned char out = (sc[1] - sc[0] > (double)thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```