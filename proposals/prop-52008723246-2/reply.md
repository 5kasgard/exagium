```hypothesis
Family: statfeat-mlp — hand-crafted anomaly statistics over the 64-sample window (spike z-scores, max first/second differences and their positions, level shift between halves, diff-variance ratio between halves for frequency change, lag-1 autocorrelation per half, kurtosis/skew, exceedance counts), standardized, then a 16-unit ReLU MLP.
Why: the anomalies are local, structured events (spike, +6sd shift, frequency change) that simple window statistics separate almost linearly; anofeat-style features already hit 0.975 at ~8.8k instr/item, and a tiny MLP on 20 features should reach ~0.98 like feat-mlp but at a few hundred instructions per item (feature pass is O(64), network is 20x16x2).
Cost target: well under 2000 instr/item with accuracy at or above label-linear (0.9595) and hopefully near 0.98.
Falsification: if dev accuracy stays at the majority floor (~0.895) or the C feature pass diverges from training features (large train/dev mismatch), the hypothesis fails.
```
```python
"""statfeat-mlp: hand-crafted anomaly window statistics + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x46415431, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
Features are computed identically in infer.c (double precision)."""
import json, math, struct, sys

import numpy as np

F, H = 20, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, EPS = 1, 3e-3, 1e-4, 64, 600000, 150, 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def ac1(a):
    am = a.mean(1, keepdims=True)
    c = a - am
    return (c[:, :-1] * c[:, 1:]).sum(1) / ((c * c).sum(1) + EPS)


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    m = v.mean(1, keepdims=True)
    c = v - m
    sd = np.sqrt((c * c).mean(1)) + EPS
    z = c / sd[:, None]
    d = np.diff(v, axis=1)                      # (n,63)
    ad = np.abs(d)
    dsd = np.sqrt(((d - d.mean(1, keepdims=True)) ** 2).mean(1)) + EPS
    j = ad.argmax(1)
    dd = np.diff(v, 2, axis=1)                  # (n,62)
    dsdd = np.sqrt(((dd - dd.mean(1, keepdims=True)) ** 2).mean(1)) + EPS
    h1, h2 = v[:, :32], v[:, 32:]
    d1, d2 = d[:, :31], d[:, 32:]
    sd1 = np.sqrt(((d1 - d1.mean(1, keepdims=True)) ** 2).mean(1)) + EPS
    sd2 = np.sqrt(((d2 - d2.mean(1, keepdims=True)) ** 2).mean(1)) + EPS
    a1, a2 = ad[:, :31].max(1), ad[:, 32:].max(1)
    cols = [
        m[:, 0] / 4.0,
        sd,
        z.max(1),
        -z.min(1),
        ad.max(1) / sd,                      # spike vs window scale
        j / 63.0,
        ad.mean(1),
        (h2.mean(1) - h1.mean(1)) / sd,      # level shift
        np.log(sd2 / sd1 + EPS),             # frequency change
        np.abs(dd).max(1) / sd,
        ((z > 3) | (z < -3)).mean(1),
        ac1(v),
        ac1(h1),
        ac1(h2),
        np.abs(v[:, 2:] - v[:, :-2]).max(1) / sd,
        (ad > 3 * dsd).mean(1),
        np.log(a1 / a2 + EPS),
        (z ** 4).mean(1),
        (z ** 3).mean(1),
        (v.max(1) - v.min(1)) / (2 * sd),
    ]
    return np.stack(cols, 1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    P = feats(X)
    mu, sg = P.mean(0), P.std(0) + 1e-9
    Z = ((P - mu) / sg).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy = Z[idx], y[idx]
            a = zz @ W1 + b1
            hh = np.maximum(a, 0)

            def sg2(S):
                S = S - S.max(axis=1, keepdims=True)
                Q = np.exp(S)
                Q /= Q.sum(axis=1, keepdims=True)
                Q[np.arange(len(yy)), yy] -= 1.0
                return (Q / len(yy)).astype(np.float32)
            g = sg2(hh @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [zz.T @ gh + L2 * W1, gh.sum(0), hh.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46415431, F, H, C)
    out += mu.astype("<f4").tobytes() + (P.std(0) + 1e-9).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statfeat-mlp: ./infer weights.bin in.rec N — 20 hand-crafted anomaly features + 16-unit ReLU MLP.
 * Weights: int32 magic 0x46415431, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* mean/std of a double slice */
static void ms(const double *a, int n, double *m, double *s) {
    double sm = 0, sv = 0;
    for (int i = 0; i < n; i++) sm += a[i];
    *m = sm / n;
    for (int i = 0; i < n; i++) { double c = a[i] - *m; sv += c * c; }
    *s = sqrt(sv / n) + EPS;
}

/* lag-1 autocorrelation of a slice */
static double ac1(const double *a, int n) {
    double m, s, num = 0;
    ms(a, n, &m, &s);
    for (int i = 0; i + 1 < n; i++) num += (a[i] - m) * (a[i + 1] - m);
    double den = 0;
    for (int i = 0; i < n; i++) { double c = a[i] - m; den += c * c; }
    return num / (den + EPS);
}

static void features(const unsigned char *x, int d, double *f) {
    double v[64], z[64], dif[64], dd[64], ad[64], add[64];
    for (int i = 0; i < d; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    double m, sd;
    ms(v, d, &m, &sd);
    for (int i = 0; i < d; i++) z[i] = (v[i] - m) / sd;
    int nd = d - 1;
    for (int i = 0; i < nd; i++) { dif[i] = v[i + 1] - v[i]; ad[i] = fabs(dif[i]); }
    double dm, dsd;
    ms(dif, nd, &dm, &dsd);
    int jmax = 0;
    for (int i = 1; i < nd; i++) if (ad[i] > ad[jmax]) jmax = i;
    int ndd = d - 2;
    for (int i = 0; i < ndd; i++) { dd[i] = v[i + 2] - 2 * v[i + 1] + v[i]; add[i] = fabs(dd[i]); }
    double ddm, dsdd;
    ms(dd, ndd, &ddm, &dsdd);
    int h1n = d / 2, h2n = d - h1n;
    double m1, s1z, m2, s2z;
    ms(v, h1n, &m1, &s1z); ms(v + h1n, h2n, &m2, &s2z);
    double sd1, sd2;
    ms(dif, h1n - 1, &dm, &sd1); ms(dif + h1n, h2n - 1, &dm, &sd2);
    double mx1 = 0, mx2 = 0, lag2 = 0, cnt3 = 0, cntb = 0, k4 = 0, k3 = 0;
    double vmin = v[0], vmax = v[0];
    for (int i = 0; i < h1n - 1; i++) if (ad[i] > mx1) mx1 = ad[i];
    for (int i = h1n; i < nd; i++) if (ad[i] > mx2) mx2 = ad[i];
    for (int i = 0; i + 2 < d; i++) { double a = fabs(v[i + 2] - v[i]); if (a > lag2) lag2 = a; }
    for (int i = 0; i < d; i++) {
        if (z[i] > 3 || z[i] < -3) cnt3 += 1.0 / d;
        if (i < nd && fabs(dif[i]) > 3 * dsd) cntb += 1.0 / d;
        k4 += z[i] * z[i] * z[i] * z[i] / d;
        k3 += z[i] * z[i] * z[i] / d;
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    double r1 = 0;
    { double num = 0, den = 0; for (int i = 0; i < d; i++) { double c = v[i] - m; den += c * c; if (i + 1 < d) num += c * (v[i + 1] - m); } r1 = num / (den + EPS); }
    f[0]  = m / 4.0;
    f[1]  = sd;
    f[2]  = z[0]; for (int i = 1; i < d; i++) if (z[i] > f[2]) f[2] = z[i];
    f[3]  = -z[0]; for (int i = 1; i < d; i++) if (-z[i] > f[3]) f[3] = -z[i];
    f[4]  = ad[jmax] / sd;
    f[5]  = (double)jmax / (double)(d - 1);
    f[6]  = 0; for (int i = 0; i < nd; i++) f[6] += ad[i]; f[6] /= nd;
    f[7]  = (m2 - m1) / sd;
    f[8]  = log(sd2 / sd1 + EPS);
    f[9]  = add[0]; for (int i = 1; i < ndd; i++) if (add[i] > f[9]) f[9] = add[i]; f[9] /= sd;
    f[10] = cnt3;
    f[11] = r1;
    f[12] = ac1(v, h1n);
    f[13] = ac1(v + h1n, h2n);
    f[14] = lag2 / sd;
    f[15] = cntb;
    f[16] = log(mx1 / mx2 + EPS);
    f[17] = k4;
    f[18] = k3;
    f[19] = (vmax - vmin) / (2 * sd);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *w = (float *)slurp(argv[1], &nw);
    if (nw < 16 || memcmp(w, "FAT1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t Fi, Hi, Ci;
    memcpy(&Fi, w + 1, 4); memcpy(&Hi, w + 2, 4); memcpy(&Ci, w + 3, 4);
    long F = Fi, H = Hi, C = Ci;
    if (F < 1 || F > 1024 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * F + F * H + H + H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = w + 4, *sg = mu + F, *W1 = sg + F, *b1 = W1 + F * H, *W2 = b1 + H, *b2 = W2 + H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[1024], zf[1024], acc[4096], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, 64, f);
        for (long j = 0; j < F; j++) zf[j] = (f[j] - mu[j]) / sg[j];
        for (long u = 0; u < H; u++) {
            double a = b1[u];
            for (long j = 0; j < F; j++) a += zf[j] * W1[j * H + u];
            acc[u] = a > 0 ? a : 0;
        }
        for (long c = 0; c < C; c++) s[c] = b2[c];
        for (long u = 0; u < H; u++)
            for (long c = 0; c < C; c++) s[c] += acc[u] * W2[u * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```