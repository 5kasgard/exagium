```hypothesis
Family: label-anomaly-feat — a feature-detector family. Instead of per-byte lookup tables, both train.py and infer.c compute a fixed set of 28 interpretable time/spectral features per 64-sample window: extreme z-scores (spike), smoothed extremes, split-point mean shift (level shift), first-difference extremes, and per-bin half-vs-half log-power ratios plus best-frequency indices from a small DFT (frequency change). A logistic layer over these standardized features is trained full-batch with Adam (fully deterministic, no RNG).
Why it should do well: the three anomaly types (spike, level shift, frequency change) map almost directly onto single features, so a linear model in this space should beat the per-byte linear table, which must learn such statistics implicitly at far higher capacity/cost. Inference is ~2k FLOPs+trig per item, cheaper than the 64xW table walk when W>=32.
What would show it fails: dev accuracy at or below label-linear's, meaning the injected anomalies are not captured by these statistics (e.g. anomalies are subtler than point/shift/spectral changes).
```
```python
"""label-anomaly-feat: fixed anomaly-detector features + logistic layer.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, full-batch, no RNG)
Features (on z-scored dequantized samples): spike extremes, smoothed spike, split-mean shift,
first-difference extremes, half-window DFT log-power ratios, best-frequency indices, total power ratio.
Weights: int32 magic 0x41464531, F, C, d(=64); float32 mu, sd, fmean[F], fsd[F], W[F][C], b[C]."""
import json, struct, sys
import numpy as np

K = 12          # DFT bins per half window
NF = 28         # number of features
EPS = 1e-9
LR, L2, STEPS = 0.05, 1e-4, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequant(X):
    return (X.astype(np.float64) - 127.5) * (8.0 / 255.0)


def features(z, K=K):
    n = z.shape[0]
    F = np.zeros((n, NF))
    az = np.abs(z)
    s = np.sort(az, axis=1)
    F[:, 0] = s[:, -1]
    F[:, 1] = s[:, -2]
    F[:, 2] = az.mean(axis=1)
    F[:, 3] = z.std(axis=1) + EPS
    cs = np.cumsum(z, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for sp in range(8, 57):
        d = np.abs(cs[:, sp - 1] / sp - (tot - cs[:, sp - 1]) / (64 - sp))
        best = np.maximum(best, d)
    F[:, 4] = best
    F[:, 5] = np.abs(z[:, 32:].mean(axis=1) - z[:, :32].mean(axis=1))
    dz = np.abs(np.diff(z, axis=1))
    F[:, 6] = dz.max(axis=1)
    F[:, 7] = dz[:, 32:].max(axis=1)
    nn = np.arange(32)
    E = np.exp(-2j * np.pi * np.outer(np.arange(1, K + 1), nn) / 32.0) / 32.0
    P1 = np.abs(E @ z[:, :32].T) ** 2
    P2 = np.abs(E @ z[:, 32:].T) ** 2
    rat = np.log((P2 + EPS).T / (P1 + EPS).T)
    F[:, 8:8 + K] = rat
    F[:, 20] = P1.argmax(axis=0) / K
    F[:, 21] = P2.argmax(axis=0) / K
    F[:, 22] = np.abs(F[:, 20] - F[:, 21])
    F[:, 23] = np.log((P2.sum(axis=0) + EPS) / (P1.sum(axis=0) + EPS))
    F[:, 24] = np.abs(rat).max(axis=1)
    F[:, 25] = az[:, :32].max(axis=1)
    F[:, 26] = az[:, 32:].max(axis=1)
    sm = np.abs(z[:, :-2] + z[:, 1:-1] + z[:, 2:]) / np.sqrt(3.0)
    F[:, 27] = sm.max(axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    v = dequant(X)
    mu = v.mean()
    sd = v.std() or 1.0
    z = (v - mu) / sd
    F = features(z)
    fm = F.mean(axis=0)
    fs = F.std(axis=0); fs[fs < 1e-12] = 1.0
    Fs = (F - fm) / fs
    n = len(Fs)
    W = np.zeros((NF, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Fs @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Fs.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41464531, NF, C, d)
    out += struct.pack("<2f", mu, sd)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomaly-feat: fixed anomaly features + logistic layer. ./infer weights.bin in.rec N
 * Output: one record per input, one byte = argmax class (first max wins). Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 12
#define NF 28
#define D 64
#define EPS 1e-9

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

static double z[D], feat[NF];

static void compute_feat(const unsigned char *xi) {
    double mu, sd;
    /* caller passes mu, sd via globals to avoid long signatures */
    extern double g_mu, g_sd;
    for (int i = 0; i < D; i++) {
        double v = ((double)xi[i] - 127.5) * (8.0 / 255.0);
        z[i] = (v - g_mu) / g_sd;
    }
    double a0 = 0, a1 = 0; /* two largest |z| */
    for (int i = 0; i < D; i++) {
        double a = fabs(z[i]);
        if (a > a0) { a1 = a0; a0 = a; } else if (a > a1) a1 = a;
    }
    feat[0] = a0; feat[1] = a1;
    double m = 0, m2 = 0;
    for (int i = 0; i < D; i++) { m += z[i]; m2 += z[i] * z[i]; }
    m /= D;
    feat[2] = 0;
    for (int i = 0; i < D; i++) feat[2] += fabs(z[i]);
    feat[2] /= D;
    feat[3] = sqrt(m2 / D - m * m) + EPS;
    double cs = 0, best = 0, tot = 0;
    for (int i = 0; i < D; i++) tot += z[i];
    for (int sp = 8; sp <= 56; sp++) {
        cs = 0;
        for (int i = 0; i < sp; i++) cs += z[i];
        double d2 = fabs(cs / sp - (tot - cs) / (D - sp));
        if (d2 > best) best = d2;
    }
    feat[4] = best;
    double m1 = 0, mh = 0;
    for (int i = 0; i < 32; i++) m1 += z[i];
    for (int i = 32; i < 64; i++) mh += z[i];
    feat[5] = fabs(mh / 32.0 - m1 / 32.0);
    double dmax = 0, dmax2 = 0;
    for (int i = 0; i < 63; i++) {
        double dd = fabs(z[i + 1] - z[i]);
        if (dd > dmax) dmax = dd;
        if (i >= 32 && dd > dmax2) dmax2 = dd;
    }
    feat[6] = dmax; feat[7] = dmax2;
    double p1[K], p2[K], sr1 = 0, sr2 = 0;
    int b1 = 0, b2 = 0;
    for (int k = 0; k < K; k++) {
        double c1 = 0, s1 = 0, c2 = 0, s2 = 0;
        for (int n = 0; n < 32; n++) {
            double ang = 2.0 * M_PI * (k + 1) * n / 32.0;
            c1 += z[n] * cos(ang);      s1 -= z[n] * sin(ang);
            c2 += z[32 + n] * cos(ang); s2 -= z[32 + n] * sin(ang);
        }
        p1[k] = (c1 * c1 + s1 * s1) / 1024.0;
        p2[k] = (c2 * c2 + s2 * s2) / 1024.0;
        sr1 += p1[k]; sr2 += p2[k];
        if (p1[k] > p1[b1]) b1 = k;
        if (p2[k] > p2[b2]) b2 = k;
    }
    double mabs = 0;
    for (int k = 0; k < K; k++) {
        feat[8 + k] = log((p2[k] + EPS) / (p1[k] + EPS));
        if (fabs(feat[8 + k]) > mabs) mabs = fabs(feat[8 + k]);
    }
    feat[20] = (double)b1 / K;
    feat[21] = (double)b2 / K;
    feat[22] = fabs(feat[20] - feat[21]);
    feat[23] = log((sr2 + EPS) / (sr1 + EPS));
    feat[24] = mabs;
    double h0 = 0, h1 = 0;
    for (int i = 0; i < 32; i++) { if (fabs(z[i]) > h0) h0 = fabs(z[i]); if (fabs(z[32 + i]) > h1) h1 = fabs(z[32 + i]); }
    feat[25] = h0; feat[26] = h1;
    double sm = 0, s3 = sqrt(3.0);
    for (int i = 0; i + 2 < D; i++) {
        double t = fabs(z[i] + z[i + 1] + z[i + 2]) / s3;
        if (t > sm) sm = t;
    }
    feat[27] = sm;
}

double g_mu = 0, g_sd = 1;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *w = (float *)slurp(argv[1], &nw);
    if (nw < 32 || *(int32_t *)w != 0x41464531) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = (int)w[1], C = (int)w[2], d = (int)w[3];
    long expect = 16 + 4L * (2 + 2 * F + (long)F * C + C);
    if (F != NF || C < 1 || C > 256 || d != D || nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    float mu = w[4], sd = w[5];
    const float *fm = w + 6, *fs = fm + F, *W = fs + F, *b = W + (long)F * C;
    if (!(sd > 0.0f)) { fprintf(stderr, "bad weights\n"); return 3; }
    g_mu = mu; g_sd = sd;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char ob[1];
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feat(xi);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < NF; f++) s += (double)W[(long)f * C + c] * (feat[f] - fm[f]) / fs[f];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```