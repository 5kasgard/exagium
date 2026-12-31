```hypothesis
Family: label-anofeat — engineered time-series anomaly features (raw samples, first/second differences,
half-mean shift, diff-energy ratio, lag-1 autocorrelation) fed to a class-weighted multinomial logistic
regressor with an accuracy-tuned decision threshold.
Why: the three injected anomaly types (spike, level shift, frequency change) are each nearly linearly
separable in this feature space — spikes dominate second differences, level shifts dominate the half-mean
difference, frequency changes shift the diff-energy ratio and lag-1 autocorrelation. A 192-dim linear model
on standardized features should beat label-linear, which must learn these derivative features implicitly
from per-byte tables and sees only marginal byte distributions.
Test: compare dev accuracy vs label-linear. If dev accuracy does not exceed label-linear's (i.e. does not
clearly beat ~0.895 majority floor + margin), the feature set is not capturing the injections and the
family fails.
```
```python
"""label-anofeat: engineered anomaly features + class-weighted logistic regression + tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG needed)
Features (per d-byte window): d raw bytes, d-1 first diffs, d-2 second diffs,
[half-mean shift, diff2-energy/diff-energy ratio, lag-1 autocorr] => F = 3d.
Standardized with train mu/1/sd; softmax with class weights n/(2*n_c); Adam full-batch.
Threshold (bias on class 1) tuned for accuracy on the tuning split (last 20% of train, file order).
Weights: int32 magic 0x414E4F31, F, C; float32 mu[F], isd[F], W[F*C], b[C], thr."""
import json, struct, sys

import numpy as np

LAM, LR, ITERS = 1e-3, 0.05, 3000
MAGIC = 0x414E4F31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xd = X.astype(np.float64)
    h = Xd.shape[1] // 2
    d1 = Xd[:, 1:] - Xd[:, :-1]
    d2 = Xd[:, 2:] - 2.0 * Xd[:, 1:-1] + Xd[:, :-2]
    m = Xd.mean(1, keepdims=True)
    v = Xd - m
    ac1 = (v[:, :-1] * v[:, 1:]).sum(1) / ((v * v).sum(1) + 1e-9)
    half = Xd[:, h:].mean(1) - Xd[:, :h].mean(1)
    ratio = (d2 * d2).mean(1) / ((d1 * d1).mean(1) + 1e-9)
    extra = np.stack([half, ratio, ac1], axis=1)
    return np.concatenate([Xd, d1, d2, extra], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = feats(X).shape[1]
    mu = feats(X).mean(0)
    sd = feats(X).std(0)
    sd[sd == 0] = 1.0
    Z = (feats(X) - mu) / sd
    # class weights for imbalance
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = n / (2.0 * np.maximum(cnt, 1.0))
    sw = w[y]
    sw /= sw.sum()
    W = np.zeros((F, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    for t in range(1, ITERS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None]
        gW = Z.T @ G + LAM * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # threshold tuning on tuning split = last 20% of train rows (file order)
    ntr = n - n // 5
    Zt = Z[ntr:]
    yt = y[ntr:]
    dif = (Zt @ W + b)[:, 1] - (Zt @ W + b)[:, 0]
    order = np.argsort(dif, kind="stable")
    ds, ys = dif[order], yt[order]
    npos = (ys == 1).sum(); nneg = (ys == 0).sum()
    best_acc, best_thr = -1.0, 0.0
    tp_below = 0  # positives with dif <= current threshold
    cands = np.concatenate([[-1e18], (ds[:-1] + ds[1:]) / 2.0, [1e18]])
    # accuracy if predict 1 iff dif > thr: tp = npos - (#pos <= thr), fp = nneg - (#neg <= thr)
    for thr in cands:
        le_pos = np.searchsorted(ds[ys == 1], thr, side="right")
        le_neg = np.searchsorted(ds[ys == 0], thr, side="right")
        acc = (le_pos + (nneg - le_neg)) / len(ys)
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    thr = -best_thr  # infer adds thr to score[1]; pred 1 iff (s1-s0)+thr > 0
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features per d-byte record (double precision, same as train.py):
 *   raw bytes, first diffs, second diffs, half-mean shift, diff2/diff energy ratio, lag-1 autocorr.
 * score_c = b[c] + sum_f W[f][c]*(f - mu[f])*isd[f]; pred = 1 iff score1 + thr > score0 (else 0).
 * Format: int32 magic 0x414E4F31, F, C; float32 mu[F], isd[F], W[F*C], b[C], thr. */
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

static float getf(const unsigned char *b, long i) {
    float v; memcpy(&v, b + 4 * i, 4); return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x414E4F31 || C != 2 || F < 6 || F > 100000) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 12 + 4L * (2L * F + 2L * F + 1L);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *mu = wb + 12, *isd = mu + 4L * F, *W = isd + 4L * F;
    const unsigned char *bb = W + 4L * F * C, *thr = bb + 4L * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)F);
    double *sc = malloc(sizeof(double) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (3L * (long)k != F) { fprintf(stderr, "item %ld is %u bytes, expected F/3=%d features\n", i, k, F / 3); return 3; }
        int d = (int)k, h = d / 2;
        double s1 = 0, s2 = 0, s11 = 0, mean = 0;
        for (int j = 0; j < d; j++) { double v = xi[j]; mean += v; s2 += v * v; s1 += v; }
        mean /= d;
        double var = 0, ac = 0;
        for (int j = 0; j < d; j++) { double dv = xi[j] - mean; var += dv * dv; if (j + 1 < d) ac += dv * (xi[j + 1] - mean); }
        double half = 0, half2 = 0;
        for (int j = 0; j < h; j++) half += xi[j];
        for (int j = h; j < d; j++) half2 += xi[j];
        double e1 = 0, e2 = 0;
        for (int j = 0; j + 1 < d; j++) { double dv = (double)xi[j + 1] - xi[j]; e1 += dv * dv; }
        for (int j = 0; j + 2 < d; j++) { double dv = (double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j]; e2 += dv * dv; }
        long p = 0;
        for (int j = 0; j < d; j++) fv[p++] = xi[j];
        for (int j = 0; j + 1 < d; j++) fv[p++] = (double)xi[j + 1] - xi[j];
        for (int j = 0; j + 2 < d; j++) fv[p++] = (double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j];
        fv[p++] = half2 / (d - h) - half / h;
        fv[p++] = (e2 / (d - 2)) / (e1 / (d - 1) + 1e-9);
        fv[p++] = ac / (var + 1e-9);
        for (int c = 0; c < C; c++) {
            double s = getf(bb, c);
            for (int f = 0; f < F; f++)
                s += (double)getf(W, (long)f * C + c) * (fv[f] - (double)getf(mu, f)) * (double)getf(isd, f);
            sc[c] = s;
        }
        double t;
        { float tf; memcpy(&tf, thr, 4); t = tf; }
        unsigned char best = ((sc[1] + t) > sc[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```