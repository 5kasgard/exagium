```hypothesis
Family: label-anofeat — hand-crafted anomaly features + logistic head. The card's anomalies are exactly three
mechanisms (single spike, level shift, frequency change), so instead of letting a table model rediscover them from
256^64 raw byte patterns, I extract per-window statistics targeted at each mechanism: max |second difference| (spike),
max split-point mean difference (level shift), half-window zero-crossing and difference-std ratios (frequency change),
plus basic moments. A deterministic L2 logistic regression on ~18 features trained full-batch with Adam should
separate the 10% positives far better than a linear table over z-scored byte lookups, at a fraction of the cost
(18 cheap passes over 64 bytes, no big table lookups). Failure mode: if the injected anomalies are subtler than the
generator description suggests (e.g. small spikes or shifts near noise level), the fixed features may miss them and
dev accuracy could fall below label-linear; in that case this family should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + L2 logistic regression (deterministic, seed 1).
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x41465031, nf, C; float32 mu[nf], invsd[nf], W[nf], b (single logit, class 1 if > 0)."""
import json, struct, sys
import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 4000
MAGIC = 0x41465031


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n,64) uint8 bytes -> (n,18) float64 features
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = v.shape
    mean = v.mean(1)
    std = v.std(1)
    mx, mn = v.max(1), v.min(1)
    d1 = np.diff(v, axis=1)                      # (n,63)
    m1, s1 = np.abs(d1).max(1), d1.std(1)
    d2 = (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]) / 2.0   # (n,62)
    m2, a2 = np.abs(d2).max(1), np.abs(d2).mean(1)
    # level shift: best split of |mean(left)-mean(right)|, split s in 8..56
    cs = np.cumsum(v, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for s in range(8, 57):
        ml = cs[:, s - 1] / s
        mr = (tot - cs[:, s - 1]) / (d - s)
        best = np.maximum(best, np.abs(ml - mr))
    # zero crossings of (v - mean) per half
    c = v - mean[:, None]
    sgn = np.sign(c)
    zc = (sgn[:, 1:] * sgn[:, :-1] < 0)
    z1 = zc[:, :31].sum(1).astype(np.float64)
    z2 = zc[:, 31:].sum(1).astype(np.float64)
    zr = (z2 - z1) / (z1 + z2 + 1.0)
    h1, h2 = d1[:, :31].std(1), d1[:, 31:].std(1)
    F = np.column_stack([mean, std, mx, mn, m1, s1, m2, best, z1, z2, zr,
                         h1, h2, h2 - h1, a2, mx - mn,
                         np.log1p(m2), np.log1p(m1)])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, nf = Z.shape
    Zb = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(nf + 1)
    m = np.zeros_like(w); vv = np.zeros_like(w)
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-Zb @ w))
        g = Zb.T @ (p - y) / n
        g[:-1] += L2 * w[:-1]
        m = 0.9 * m + 0.1 * g
        vv = 0.999 * vv + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    Wb, b = w[:-1], w[-1]
    out = struct.pack("<3i", MAGIC, nf, 2)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += Wb.astype("<f4").tobytes() + np.array([b], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features must match train.py exactly. Weights: magic, nf, C; mu[nf], invsd[nf], W[nf], b (float32). */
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define NF 18
#define D 64

static void features(const unsigned char *xb, double *F) {
    double v[D], cs[D];
    double sum = 0;
    for (int i = 0; i < D; i++) { v[i] = xb[i] / 255.0 * 8.0 - 4.0; sum += v[i]; cs[i] = sum; }
    double mean = sum / D, var = 0, mx = v[0], mn = v[0];
    for (int i = 0; i < D; i++) { var += (v[i]-mean)*(v[i]-mean); if (v[i]>mx) mx=v[i]; if (v[i]<mn) mn=v[i]; }
    double std = sqrt(var / D);
    double d1[D-1];
    double m1 = 0, s1s = 0;
    for (int i = 0; i < D-1; i++) { d1[i] = v[i+1]-v[i]; if (fabs(d1[i])>m1) m1 = fabs(d1[i]); s1s += d1[i]*d1[i]; }
    double s1 = sqrt(s1s / (D-1));
    double m2 = 0, a2 = 0;
    for (int i = 1; i < D-1; i++) {
        double dd = (v[i+1] - 2*v[i] + v[i-1]) / 2.0;
        if (fabs(dd) > m2) m2 = fabs(dd);
        a2 += fabs(dd);
    }
    a2 /= (D-2);
    double best = 0;
    for (int s = 8; s <= 56; s++) {
        double ml = cs[s-1] / s, mr = (sum - cs[s-1]) / (D - s);
        if (fabs(ml-mr) > best) best = fabs(ml-mr);
    }
    double z1 = 0, z2 = 0;
    for (int i = 1; i < D; i++) {
        if ((v[i]-mean)*(v[i-1]-mean) < 0) { if (i-1 < 31) z1++; else z2++; }
    }
    double zr = (z2 - z1) / (z1 + z2 + 1.0);
    double s1a = 0, s1b = 0;
    for (int i = 0; i < 31; i++) s1a += d1[i]*d1[i];
    for (int i = 32; i < D-1; i++) s1b += d1[i]*d1[i];
    double h1 = sqrt(s1a/31), h2 = sqrt(s1b/30);
    F[0]=mean; F[1]=std; F[2]=mx; F[3]=mn; F[4]=m1; F[5]=s1; F[6]=m2; F[7]=best;
    F[8]=z1; F[9]=z2; F[10]=zr; F[11]=h1; F[12]=h2; F[13]=h2-h1; F[14]=a2; F[15]=mx-mn;
    F[16]=log1p(m2); F[17]=log1p(m1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf, C;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb+4, 4); memcpy(&C, wb+8, 4);
    if (magic != 0x41465031 || nf != NF || C != 2 ||
        nw != 12 + 4L*(3*nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb+12), *invsd = mu + nf,
                *W = invsd + nf, *bp = W + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        double s = *bp;
        for (int j = 0; j < NF; j++) s += W[j] * ((F[j] - mu[j]) * invsd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```