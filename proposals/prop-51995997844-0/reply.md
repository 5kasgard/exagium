```hypothesis
Family: label-tempresid — a parametric temporal-residual anomaly detector. Windows are 64-sample noisy sinusoids; anomalies are gross (a ±8sd spike, a +6sd level shift, or a frequency change), so four cheap robust per-window features capture them directly: (1) max absolute deviation from the window median scaled by MAD (spike), (2) mean of the top-4 deviations (multiple outliers / shift), (3) max deviation of 8-sample segment means from the window median (level shift), (4) mean first-difference energy (frequency change). A deterministic ridge logistic regression (Newton/IRLS, no randomness) maps these features to the label; the decision offset is tuned on the card's last-20% tuning split, then refit on all of train. Weights are just 5 floats, so infer.c is ~64 median/segment ops per item — far cheaper per item than the 64×256 table lookups of label-linear, and the inductive bias should beat a learned per-position linear table on 4000 examples with ~9.5% positives. Failure mode: if anomalies are only detectable via the exact per-position sinusoid phase (features saturate or overlap), dev accuracy would fall to/below the ~0.895 majority floor — that outcome would falsify the hypothesis.
```
```python
"""label-tempresid: robust temporal-residual features + ridge logistic regression for
fixed-size byte windows (anomaly-style tasks). Deterministic: no randomness anywhere.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (computed on raw byte values as floats): f1 max |x-median|/MAD (spike),
f2 mean of top-4 |x-median|/MAD, f3 max |8-sample segment mean - median|/(MAD/sqrt(8))
(level shift), f4 mean |diff|/(MAD*sqrt(2)) (roughness / frequency change).
Ridge logistic fit by Newton's method (30 iters). Decision offset tuned on the last
20% of train rows (file order) for accuracy, then weights refit on all rows.
Weights format: int32 magic 0x31535254, int32 d, int32 nf=4, float32 w[nf], float32 bias."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31535254
LAMS = (0.01, 0.1, 1.0, 10.0)
ITERS = 30
SEG = 8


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
    m = np.median(X, axis=1)
    ad = np.abs(X - m[:, None])
    mads = np.maximum(np.median(ad, axis=1), 8.0)
    srt = np.sort(ad, axis=1)
    topk = min(4, d)
    f1 = srt[:, -1] / mads
    f2 = srt[:, -topk:].mean(axis=1) / mads
    dd = (d // SEG) * SEG
    seg = X[:, :dd].reshape(n, -1, SEG).mean(axis=2) if dd else m[:, None]
    f3 = np.abs(seg - m[:, None]).max(axis=1) / (mads / math.sqrt(SEG))
    dif = np.abs(np.diff(X, axis=1)) if d > 1 else np.zeros((n, 1))
    f4 = dif.mean(axis=1) / (mads * math.sqrt(2.0))
    return np.stack([f1, f2, f3, f4], axis=1)


def fit(F, y, lam):
    A = np.concatenate([F, np.ones((len(F), 1))], axis=1)
    w = np.zeros(A.shape[1])
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        g = A.T @ (p - y) + lam * w
        S = p * (1.0 - p)
        H = A.T @ (A * S[:, None]) + lam * np.eye(A.shape[1])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w[:-1], w[-1]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = len(y)
    ntr = (n * 4) // 5
    Ftr, ytr, Ftu, ytu = F[:ntr], y[:ntr], F[ntr:], y[ntr:]

    best = (-1.0, LAMS[0], float(np.max(Ftu @ np.zeros(4))))  # placeholder
    best_acc, best_lam, best_tau = -1.0, LAMS[0], 0.0
    for lam in LAMS:
        w, b = fit(Ftr, ytr, lam)
        s = Ftu @ w + b
        taus = [float(np.max(s)) + 1e-9] + [float(v) for v in np.unique(s)] + [float(np.min(s)) - 1e-9]
        for tau in taus:
            acc = float(np.mean((s > tau) == (ytu == 1)))
            if acc > best_acc:
                best_acc, best_lam, best_tau = acc, lam, tau

    w, b = fit(F, y, best_lam)
    bias = b - best_tau
    out = struct.pack("<3i", MAGIC, d, 4)
    out += np.concatenate([w, [bias]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tempresid infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31535254, int32 d, int32 nf (must be 4), float32 w[nf], float32 bias.
 * Each input record is d bytes; computes 4 robust temporal features and outputs one byte:
 * 1 if w.f + bias > 0, else 0. libc/libm only, C11. */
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
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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
    return x < y ? -1 : x > y ? 1 : 0;
}

/* median as numpy computes it for even n: mean of the two middle order statistics */
static double median_of(const double *v, int n) {
    double *t = malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    if (!t) exit(3);
    memcpy(t, v, sizeof(double) * (size_t)n);
    qsort(t, (size_t)n, sizeof(double), cmp_dbl);
    double m = (n % 2) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
    free(t);
    return m;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, nf;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (magic != 0x31535254 || d < 2 || d > 65536 || nf != 4 ||
        nw != 12 + 4L * (nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    float wf[5];
    memcpy(wf, wb + 12, sizeof(float) * 5);
    const double bias = wf[nf];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * (size_t)d);
    double *ad = malloc(sizeof(double) * (size_t)d);
    double *seg = malloc(sizeof(double) * (size_t)d);
    if (!v || !ad || !seg) { fprintf(stderr, "oom\n"); return 3; }
    unsigned char out = 0;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (double)xi[j];
        double m = median_of(v, d);
        for (int j = 0; j < d; j++) ad[j] = fabs(v[j] - m);
        double mads = median_of(ad, d);
        if (mads < 8.0) mads = 8.0;
        double *srt = malloc(sizeof(double) * (size_t)d);
        if (!srt) return 3;
        memcpy(srt, ad, sizeof(double) * (size_t)d);
        qsort(srt, (size_t)d, sizeof(double), cmp_dbl);
        int topk = d < 4 ? d : 4;
        double s2 = 0.0;
        for (int j = d - topk; j < d; j++) s2 += srt[j];
        double f1 = srt[d - 1] / mads;
        double f2 = (s2 / topk) / mads;
        free(srt);
        int ns = 0;
        double f3 = 0.0;
        for (int s = 0; s + 8 <= d; s += 8) {
            double sm = 0.0;
            for (int j = s; j < s + 8; j++) sm += v[j];
            sm /= 8.0;
            double e = fabs(sm - m);
            if (e > f3) f3 = e;
            ns++;
        }
        f3 = ns ? f3 / (mads / 2.8284271247461903) : 0.0;
        double dif = 0.0;
        for (int j = 0; j + 1 < d; j++) dif += fabs(v[j + 1] - v[j]);
        double f4 = (dif / (d - 1)) / (mads * 1.4142135623730951);
        double sc = bias + wf[0] * f1 + wf[1] * f2 + wf[2] * f3 + wf[3] * f4;
        out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```