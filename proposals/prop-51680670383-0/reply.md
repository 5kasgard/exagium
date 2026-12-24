```hypothesis
Family: label-statslog — hand-crafted window-statistics features (spike/level-shift/frequency-change detectors: max |z|, max first/second differences, best split-point mean shift, curvature ratio, lag-1 autocorr, sign-change count, half-window sd ratio, kurtosis, etc.) followed by a multinomial logistic head trained with deterministic full-batch Adam. The three injected anomaly types (spike, level shift, frequency change) are exactly the kinds of non-linear, position-agnostic distortions that a per-byte linear table model cannot separate, but that these 14 scalar statistics expose almost linearly. The model has ~60 parameters, so it trains in seconds and infer.c costs a few hundred ns/item — far cheaper than table/MLP families. If it fails to beat label-linear on dev (e.g. because the quantized 64-byte sinusoids need joint temporal structure rather than scalar summaries), the result would show scalar window statistics are insufficient and a sequence model would be needed.
```
```python
"""label-statslog: deterministic window-statistics features + multinomial logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (seed-free, single thread)
Features (computed on decoded floats u = byte/255*8-4, standardized window z):
 mean, sd, max|z|, max|d1z|, max|d2z|, rms(d2z)/rms(d1z), best-split mean shift,
 min z, max z, mean z^4, mean z_i z_{i+1}, sign changes of d1z,
 sd(z[:32])/sd(z[32:]), max|diff u|.
Weights: magic 0x31465453, F, C, float32 fmean[F], finv[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

LR, L2, EPOCHS = 0.05, 1e-4, 600


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    u = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = u.shape
    mu = u.mean(axis=1, keepdims=True)
    sd = u.std(axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    z = (u - mu) / sd
    d1 = np.diff(z, axis=1)
    d2 = np.diff(d1, axis=1)
    c = np.cumsum(z, axis=1)
    tot = c[:, -1:]
    ks = np.arange(8, 57, 4)
    left = c[:, ks - 1] / ks
    right = (tot - c[:, ks - 1]) / (d - ks)
    h1, h2 = z[:, :32], z[:, 32:]
    s1 = h1.std(axis=1); s2 = h2.std(axis=1)
    sc = (np.diff(np.sign(d1), axis=1) != 0).sum(axis=1).astype(np.float64)
    F = [
        mu[:, 0],
        sd[:, 0],
        np.abs(z).max(axis=1),
        np.abs(d1).max(axis=1),
        np.abs(d2).max(axis=1),
        np.sqrt((d2 ** 2).mean(axis=1)) / (np.sqrt((d1 ** 2).mean(axis=1)) + 1e-9),
        np.abs(left - right).max(axis=1),
        z.min(axis=1),
        z.max(axis=1),
        (z ** 4).mean(axis=1),
        (z[:, :-1] * z[:, 1:]).mean(axis=1),
        sc,
        s1 / (s2 + 1e-9),
        np.abs(np.diff(u, axis=1)).max(axis=1),
    ]
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fraw = features(X)
    n, F = Fraw.shape
    fmean = Fraw.mean(axis=0)
    fstd = Fraw.std(axis=0)
    fstd[fstd < 1e-12] = 1.0
    Z = ((Fraw - fmean) / fstd)
    W = np.zeros((F, C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31465453, F, C, 0)
    out += fmean.astype("<f4").tobytes()
    out += (1.0 / fstd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statslog: ./infer weights.bin in.rec N
 * Recomputes the same 14 window statistics as train.py (in double), standardizes with
 * stored stats, scores with a linear head, writes the argmax class byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define KS_N 13
static const int KS[KS_N] = {8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56};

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

static void compute_feats(const unsigned char *xb, uint32_t k, double *f) {
    double u[D];
    int d = (int)k < D ? (int)k : D; /* records are 64 bytes; clamp defensively */
    double mu = 0.0;
    for (int i = 0; i < d; i++) { u[i] = (double)xb[i] / 255.0 * 8.0 - 4.0; mu += u[i]; }
    mu /= d;
    double sd = 0.0;
    for (int i = 0; i < d; i++) sd += (u[i] - mu) * (u[i] - mu);
    sd = sqrt(sd / d);
    if (sd < 1e-12) sd = 1.0;
    double z[D];
    for (int i = 0; i < d; i++) z[i] = (u[i] - mu) / sd;
    double d1[D], d2[D];
    int nd1 = d - 1, nd2 = d - 2;
    for (int i = 0; i < nd1; i++) d1[i] = z[i + 1] - z[i];
    for (int i = 0; i < nd2; i++) d2[i] = d1[i + 1] - d1[i];
    /* f0 mean, f1 sd */
    f[0] = mu; f[1] = sd;
    double mabsz = 0, mabs1 = 0, mabs2 = 0, s2 = 0, s1 = 0;
    for (int i = 0; i < d; i++) if (fabs(z[i]) > mabsz) mabsz = fabs(z[i]);
    for (int i = 0; i < nd1; i++) if (fabs(d1[i]) > mabs1) mabs1 = fabs(d1[i]);
    for (int i = 0; i < nd2; i++) { if (fabs(d2[i]) > mabs2) mabs2 = fabs(d2[i]); s2 += d2[i] * d2[i]; }
    for (int i = 0; i < nd1; i++) s1 += d1[i] * d1[i];
    f[2] = mabsz;
    f[3] = mabs1;
    f[4] = mabs2;
    f[5] = sqrt(s2 / (nd2 > 0 ? nd2 : 1)) / (sqrt(s1 / (nd1 > 0 ? nd1 : 1)) + 1e-9);
    /* best split mean shift */
    double cs[D]; double run = 0;
    for (int i = 0; i < d; i++) { run += z[i]; cs[i] = run; }
    double tot = cs[d - 1], best = 0;
    for (int ki = 0; ki < KS_N; ki++) {
        int kk = KS[ki]; if (kk >= d) continue;
        double l = cs[kk - 1] / kk;
        double r = (tot - cs[kk - 1]) / (d - kk);
        if (fabs(l - r) > best) best = fabs(l - r);
    }
    f[6] = best;
    double mnz = z[0], mxz = z[0], m4 = 0, ac = 0;
    for (int i = 0; i < d; i++) {
        if (z[i] < mnz) mnz = z[i];
        if (z[i] > mxz) mxz = z[i];
        m4 += z[i] * z[i] * z[i] * z[i];
        if (i + 1 < d) ac += z[i] * z[i + 1];
    }
    f[7] = mnz; f[8] = mxz; f[9] = m4 / d; f[10] = ac / (d - 1);
    int sc = 0;
    for (int i = 0; i + 1 < nd1; i++) {
        double s = d1[i] > 0 ? 1.0 : (d1[i] < 0 ? -1.0 : 0.0);
        double s2s = d1[i + 1] > 0 ? 1.0 : (d1[i + 1] < 0 ? -1.0 : 0.0);
        if (s != s2s) sc++;
    }
    f[11] = (double)sc;
    double m1 = 0, m2m = 0;
    for (int i = 0; i < 32 && i < d; i++) m1 += z[i];
    for (int i = 32; i < d; i++) m2m += z[i];
    m1 /= 32; m2m /= (d - 32);
    double v1 = 0, v2 = 0;
    for (int i = 0; i < 32 && i < d; i++) v1 += (z[i] - m1) * (z[i] - m1);
    for (int i = 32; i < d; i++) v2 += (z[i] - m2m) * (z[i] - m2m);
    v1 = sqrt(v1 / 32); v2 = sqrt(v2 / (d - 32));
    f[12] = v1 / (v2 + 1e-9);
    double mdu = 0;
    for (int i = 0; i + 1 < d; i++) if (fabs(u[i + 1] - u[i]) > mdu) mdu = fabs(u[i + 1] - u[i]);
    f[13] = mdu;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "STF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F < 1 || F > 1024 || C < 1 || C > 256 ||
        nw != (long)16 + 4L * (F + F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmean = (const float *)(wb + 16);
    const float *finv = fmean + F;
    const float *W = finv + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[14];
        compute_feats(xi, k, f);
        double s[256];
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double v = (f[j] - (double)fmean[j]) * (double)finv[j];
            for (int c = 0; c < C; c++) s[c] += v * (double)W[(long)j * C + c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```