```hypothesis
Family "label-anostat": a hand-crafted statistical anomaly detector (17 features per 64-sample window:
level, spread, detrended-residual shape, spike scores, split-level-shift score, sliding-block score,
zero-crossing rate per half, half-spectrum ratio, max step, edge drift) followed by a multinomial
logistic layer trained in Python; inference recomputes the features in C and does a 17x2 dot product.
Why: the anomalies are injected point/level/frequency events on smooth sinusoids, so simple residual
statistics separate them almost linearly; unlike CNN/TCN families (227+177 tries, ≤0.9645) this targets
the generative structure directly, at a few thousand instructions per item — aiming above label-linear
(0.9595 @ 2394) and near anomfeat (0.9750 @ 8789) at lower cost. Failure mode: if dev accuracy ≤ 0.96,
the feature set misses the anomaly types and the family should be dropped.
```

```python
"""label-anostat: 17 statistical anomaly features + multinomial logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy, single thread.
weights.bin: int32 magic 0x41535431, F, C; float32 mu[F], inv[F], W[C][F], b[C]."""
import json, struct, sys
import numpy as np

F = 17
SEED, LR, L2, BATCH, EPOCHS = 1, 0.02, 1e-4, 256, 400
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(b):
    x = np.asarray(b, dtype=np.float64) * 8.0 / 255.0 - 4.0
    n = len(x)
    t = np.arange(n, dtype=np.float64)
    mu = x.mean()
    sd = x.std()
    tm = t.mean()
    sl = np.dot(t - tm, x - mu) / (np.dot(t - tm, t - tm) + EPS)
    r = x - (mu + sl * (t - tm))
    rsd = np.sqrt(np.mean(r * r)) + EPS
    ar = np.abs(r)
    mar = ar.max()
    f = np.empty(F, dtype=np.float64)
    f[0] = mu
    f[1] = sd
    f[2] = np.sqrt(np.mean(r * r))
    f[3] = mar / rsd
    f[4] = (mar - ar.mean()) / rsd
    f[5] = np.mean(ar > 3.0 * rsd)
    m2 = np.mean(r * r)
    f[6] = np.mean(r * r * r * r) / (m2 * m2 + EPS) - 3.0
    f[7] = np.mean(r * r * r) / (m2 * rsd + EPS)
    cs = np.cumsum(x)
    tot = cs[-1]
    splits = np.arange(8, n - 7)
    dsplit = np.abs(cs[splits - 1] / splits - (tot - cs[splits - 1]) / (n - splits)).max()
    f[8] = dsplit / rsd
    k = 8
    c2 = np.concatenate([[0.0], np.cumsum(r)])
    win = c2[k:] - c2[:-k]
    f[9] = np.abs(win).max() / (rsd * np.sqrt(k))
    pos = r > 0.0
    zc = np.sum(pos[1:] != pos[:-1])
    h = n // 2
    p1, p2 = pos[1:h], pos[h + 1:]
    zc1 = np.sum(p1 != pos[: h - 1])
    zc2 = np.sum(p2 != pos[h:n - 1])
    f[10] = zc1 / float(h - 1)
    f[11] = zc2 / float(h - 1)
    f[12] = abs(zc1 - zc2) / float(h - 1)
    dx = np.diff(x)
    d1, d2 = dx[: h - 1], dx[h:]
    s1, s2 = d1.std() + EPS, d2.std() + EPS
    f[13] = s1 / s2 - 1.0
    ac1 = ac2 = 0.0
    for L in range(2, 9):
        a1 = r[:h]
        a2 = r[h:]
        den1 = np.dot(a1, a1) + EPS
        den2 = np.dot(a2, a2) + EPS
        ac1 += np.dot(a1[:-L], a1[L:]) / den1
        ac2 += np.dot(a2[:-L], a2[L:]) / den2
    f[14] = abs(ac1 - ac2) / 7.0
    fds = dx.std() + EPS
    f[15] = np.abs(dx).max() / fds
    f[16] = (x[-8:].mean() - x[:8].mean()) / rsd
    return f


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Xf = np.stack([features(r) for r in recs])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    inv = np.where(sd > 1e-9, 1.0 / np.where(sd > 1e-9, sd, 1.0), 1.0)
    Z = ((Xf - mu) * inv).astype(np.float64)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = n / (C * np.maximum(cnt, 1.0))
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            wsum = cw[yy].sum()
            G = P * cw[yy][:, None] / wsum
            gW = z.T @ G + L2 * W
            gb = G.sum(axis=0)
            step += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    out = struct.pack("<3i", 0x41535431, F, C)
    out += mu.astype("<f4").tobytes()
    out += inv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the 17 anomaly features per 64-byte record in double, z-scores with
 * stored stats, and applies the logistic head. Output: one byte per record, the
 * argmax class (first max wins). Weights format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 17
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

static void features(const unsigned char *bp, int d, double *f) {
    double x[512], r[512], dx[512];
    int n = d;
    double mu = 0.0;
    for (int i = 0; i < n; i++) { x[i] = bp[i] * 8.0 / 255.0 - 4.0; mu += x[i]; }
    mu /= n;
    double sd = 0.0, tm = (n - 1) / 2.0, cov = 0.0, var = 0.0;
    for (int i = 0; i < n; i++) { double e = x[i] - mu; sd += e * e; double t = i - tm; cov += t * e; var += t * t; }
    sd = sqrt(sd / n);
    double sl = cov / (var + EPS);
    double rs = 0.0, aab = 0.0, mar = 0.0;
    for (int i = 0; i < n; i++) { r[i] = x[i] - (mu + sl * (i - tm)); rs += r[i] * r[i]; }
    rs = sqrt(rs / n) + EPS;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < n; i++) {
        double a = fabs(r[i]); aab += a; if (a > mar) mar = a;
        m2 += r[i] * r[i]; m3 += r[i] * r[i] * r[i]; m4 += r[i] * r[i] * r[i] * r[i];
    }
    aab /= n; m2 /= n; m3 /= n; m4 /= n;
    int big = 0;
    for (int i = 0; i < n; i++) if (fabs(r[i]) > 3.0 * rs) big++;
    f[0] = mu; f[1] = sd; f[2] = sqrt(m2);
    f[3] = mar / rs; f[4] = (mar - aab) / rs; f[5] = (double)big / n;
    f[6] = m4 / (m2 * m2 + EPS) - 3.0; f[7] = m3 / (m2 * rs + EPS);
    double cs[513]; cs[0] = 0.0;
    for (int i = 0; i < n; i++) cs[i + 1] = cs[i] + x[i];
    double dmax = 0.0;
    for (int s = 8; s <= n - 8; s++) {
        double dd = fabs(cs[s] / s - (cs[n] - cs[s]) / (n - s));
        if (dd > dmax) dmax = dd;
    }
    f[8] = dmax / rs;
    int k = 8;
    double wmax = 0.0;
    for (int s = 0; s + k <= n; s++) {
        double w = cs[s + k] - cs[s];
        if (fabs(w) > wmax) wmax = fabs(w);
    }
    f[9] = wmax / (rs * sqrt((double)k));
    int h = n / 2, zc1 = 0, zc2 = 0;
    for (int i = 1; i < h; i++) if ((r[i] > 0) != (r[i - 1] > 0)) zc1++;
    for (int i = h + 1; i < n; i++) if ((r[i] > 0) != (r[i - 1] > 0)) zc2++;
    f[10] = (double)zc1 / (h - 1);
    f[11] = (double)zc2 / (h - 1);
    f[12] = (double)(zc1 > zc2 ? zc1 - zc2 : zc2 - zc1) / (h - 1);
    for (int i = 0; i < n - 1; i++) dx[i] = x[i + 1] - x[i];
    double s1 = 0.0, s2 = 0.0, mdx = 0.0, sdx = 0.0;
    for (int i = 0; i < h - 1; i++) s1 += dx[i] * dx[i];
    for (int i = h; i < n - 1; i++) s2 += dx[i] * dx[i];
    for (int i = 0; i < n - 1; i++) { double a = fabs(dx[i]); if (a > mdx) mdx = a; sdx += dx[i] * dx[i]; }
    f[13] = sqrt(s1 / (h - 1)) / (sqrt(s2 / (n - 1 - h)) + EPS) - 1.0;
    double ac1 = 0.0, ac2 = 0.0;
    for (int L = 2; L <= 8; L++) {
        double d1 = 0.0, d2 = 0.0, n1 = 0.0, n2 = 0.0;
        for (int i = 0; i < h - L; i++) { d1 += r[i] * r[i + L]; n1 += r[i] * r[i]; }
        for (int i = h; i < n - L; i++) { d2 += r[i] * r[i + L]; n2 += r[i] * r[i]; }
        ac1 += d1 / (n1 + EPS); ac2 += d2 / (n2 + EPS);
    }
    f[14] = fabs(ac1 - ac2) / 7.0;
    f[15] = mdx / (sqrt(sdx / (n - 1)) + EPS);
    double e8 = 0.0, b8 = 0.0;
    for (int i = n - 8; i < n; i++) e8 += x[i];
    for (int i = 0; i < 8; i++) b8 += x[i];
    f[16] = (e8 - b8) / 8.0 / rs;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x41535431 || F != NF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *inv = mu + F;
    const float *W = inv + F;
    const float *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double v = b[c];
            for (int j = 0; j < NF; j++) v += W[(long)c * NF + j] * ((f[j] - mu[j]) * inv[j]);
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```