```hypothesis
Family: label-anofeat — hand-crafted anomaly features (harmonic-baseline residuals) + logistic head.
Each 64-sample window is z-scored, a 6-harmonic least-squares baseline is removed, and the model
uses residual max/mean/std, a change-point (level-shift) statistic, and the per-harmonic amplitudes
(frequency fingerprint). A single logistic layer learns which deviation pattern means "injected".
Why it should win: the three anomaly types (spike, level shift, freq change) map directly onto
these statistics, so a tiny linear head on 10 informative features should beat 16k learned pixel
weights of label-linear, and inference is O(d*6) — far cheaper per item.
Failure mode: if the injected anomalies are subtle relative to natural sinusoid variation
(or frequencies outside the modeled bands), features saturate and dev accuracy falls to/below
the label-linear number; then this family should be dropped.
```

```python
"""label-anofeat: harmonic-residual anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features per window: z-score; remove mean + least-squares harmonics 1..6; residual max/mean/std,
max change-point mean shift, and the six harmonic amplitudes. Standardized, full-batch logistic GD.
Weights: int32 magic 0x31464E41 ('ANF1'), d, F, C(=2); float32 mu[F], sd[F], w[F], b."""
import json, math, struct, sys

import numpy as np

K_HARM, ITERS, LR, L2 = 6, 5000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    ang = 2.0 * math.pi * np.outer(t, np.arange(1, K_HARM + 1)) / d
    cs, sn = np.cos(ang), np.sin(ang)                       # d x K
    y = X.astype(np.float64)
    m = y.mean(axis=1, keepdims=True)
    s = np.sqrt(((y - m) ** 2).mean(axis=1, keepdims=True))
    s = np.maximum(s, 1e-9)
    z = (y - m) / s
    A = z @ cs / d                                          # n x K
    B = z @ sn / d
    r = z - 2.0 * (A @ cs.T + B @ sn.T) / d                 # residual in z units
    F = np.empty((n, 4 + K_HARM))
    F[:, 0] = np.abs(r).max(axis=1)
    F[:, 1] = np.abs(r).mean(axis=1)
    F[:, 2] = r.std(axis=1)
    c = np.cumsum(r, axis=1)
    tt = np.arange(1, d, dtype=np.float64)
    left = c[:, :-1] / tt
    right = (c[:, -1][:, None] - c[:, :-1]) / (d - tt)
    F[:, 3] = np.abs(left - right).max(axis=1)
    F[:, 4:] = np.hypot(A, B)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n, f = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.maximum(sd, 1e-8)
    Z = (F - mu) / sd
    w = np.zeros(f)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<4i", 0x31464E41, d, f, 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes harmonic-residual anomaly features per window and applies a stored linear
 * logistic head. Weights (see train.py): int32 magic 0x31464E41, d, F, C; float32 mu[F],
 * sd[F], w[F], b. Output: one byte per record, 1 if score > 0 else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K_HARM 6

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

static void features(const unsigned char *xi, int d, double *F, double *work) {
    double *z = work, *A = work + d, *B = work + d + K_HARM, *r = work + d + 2 * K_HARM;
    double mean = 0.0, var = 0.0;
    for (int t = 0; t < d; t++) mean += xi[t];
    mean /= d;
    for (int t = 0; t < d; t++) { double dv = xi[t] - mean; var += dv * dv; }
    double s = sqrt(var / d); if (s < 1e-9) s = 1e-9;
    for (int t = 0; t < d; t++) z[t] = (xi[t] - mean) / s;
    for (int k = 0; k < K_HARM; k++) {
        double a = 0.0, b = 0.0;
        for (int t = 0; t < d; t++) {
            double ang = 2.0 * M_PI * (k + 1) * t / d;
            a += z[t] * cos(ang); b += z[t] * sin(ang);
        }
        A[k] = a / d; B[k] = b / d;
    }
    double mabs = 0.0, sabs = 0.0, sv = 0.0;
    for (int t = 0; t < d; t++) {
        double fit = 0.0;
        for (int k = 0; k < K_HARM; k++) {
            double ang = 2.0 * M_PI * (k + 1) * t / d;
            fit += 2.0 * (A[k] * cos(ang) + B[k] * sin(ang));
        }
        r[t] = z[t] - fit;
        double ar = fabs(r[t]);
        if (ar > mabs) mabs = ar;
        sabs += ar;
    }
    sabs /= d;
    for (int t = 0; t < d; t++) sv += r[t] * r[t];
    sv = sqrt(sv / d);
    double cp = 0.0, csum = 0.0, total = 0.0;
    for (int t = 0; t < d; t++) total += r[t];
    for (int t = 1; t < d; t++) {
        csum += r[t - 1];
        double v = fabs(csum / t - (total - csum) / (d - t));
        if (v > cp) cp = v;
    }
    F[0] = mabs; F[1] = sabs; F[2] = sv; F[3] = cp;
    for (int k = 0; k < K_HARM; k++) F[4 + k] = sqrt(A[k] * A[k] + B[k] * B[k]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x31464E41 || d < 1 || F != 4 + K_HARM || C != 2 ||
        nw != 16L + 4L * (3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + F, *w = sd + F;
    float b; memcpy(&b, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *feat = malloc(sizeof(double) * F);
    double *work = malloc(sizeof(double) * (d + 2 * K_HARM));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, feat, work);
        double score = b;
        for (int j = 0; j < F; j++) {
            double z = (feat[j] - mu[j]) / (sd[j] > 0.0f ? sd[j] : 1e-8f);
            score += w[j] * z;
        }
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```