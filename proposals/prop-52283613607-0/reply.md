```hypothesis
Family: label-handfeat-logistic — a fixed, deterministic hand-crafted anomaly-feature extractor (jump/spike, split-level-shift, split-frequency/zero-crossing and autocorrelation-change, saturation-distance features) followed by L2-regularized logistic regression fit by full-batch IRLS (closed-form, fully deterministic, no seeds needed).
Why it should do well: the three injected anomaly types (±8sd spike, +6sd level shift, frequency change) map almost directly onto max|first/second difference|, max split-mean difference, and split zero-crossing-rate/autocorrelation differences; spikes and shifts also clip bytes to 0/255, which the max|v−median| and range features catch. A few dozen interpretable features should separate classes far better than 64×256 raw-byte lookup weights trained by SGD, at a fraction of the training and inference cost (a few hundred flops/item vs 64×W table adds).
Result that would show it does not: dev accuracy at or below label-linear (or below the ~0.895 majority floor), which would mean the anomaly signatures are not captured by these window statistics and a learned representation is genuinely needed.
```

```python
"""Hand-crafted anomaly features + L2 logistic regression (IRLS), deterministic, no RNG.
python3 -s -P train.py card.json train.in train.key weights.bin   (stdlib + numpy, single thread, one pass)
Features (22, per fixed-length byte window, decoded v=(b-127.5)/127.5):
mean, std, range; max/mean/std of |d1| and |d2| (first/second differences); max split-mean-difference;
max split log-std-ratio; zero-crossing rates of both halves and their abs difference; max |v-median|;
fraction of |d1|,|d2| above 4x their mean; lag-1 autocorrelation full/first-half/second-half;
log1p(max|d1|), log1p(max|d2|).
Weights: int32 magic 0x46545231, int32 F, int32 C, int32 0; float32 mu[F], sd[F], W[C][F], b[C].
Score class c = b[c] + sum_j W[c][j]*(f[j]-mu[j])/sd[j]; class 1 score is the trained logit, class 0 is 0."""
import json, struct, sys

import numpy as np

MAGIC = 0x46545231
F = 22
LAM, ITERS = 1e-3, 40
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n = V.shape[1]
    d1 = V[:, 1:] - V[:, :-1]
    d2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    f = [V.mean(1), V.std(1), V.max(1) - V.min(1),
         np.abs(d1).max(1), np.abs(d1).mean(1), d1.std(1),
         np.abs(d2).max(1), np.abs(d2).mean(1), d2.std(1)]
    cs = np.cumsum(V, 1)
    cs2 = np.cumsum(V * V, 1)
    tot, tot2 = cs[:, -1], cs2[:, -1]
    bmd = np.zeros(len(V))
    bsr = np.zeros(len(V))
    for s in range(1, n):
        m1 = cs[:, s - 1] / s
        m2 = (tot - cs[:, s - 1]) / (n - s)
        bmd = np.maximum(bmd, np.abs(m1 - m2))
        v1 = np.maximum(cs2[:, s - 1] / s - m1 * m1, 0.0)
        v2 = np.maximum((tot2 - cs2[:, s - 1]) / (n - s) - m2 * m2, 0.0)
        bsr = np.maximum(bsr, np.abs(np.log((np.sqrt(v1) + EPS) / (np.sqrt(v2) + EPS))))
    f += [bmd, bsr]
    h = n // 2

    def zc(W):
        d = W - W.mean(1, keepdims=True)
        return (d[:, :-1] * d[:, 1:] < 0).mean(1)

    z1, z2 = zc(V[:, :h]), zc(V[:, n - h:])
    f += [z1, z2, np.abs(z1 - z2)]
    med = np.median(V, 1)
    f.append(np.abs(V - med[:, None]).max(1))
    f.append((np.abs(d1) > 4.0 * np.abs(d1).mean(1, keepdims=True)).mean(1))
    f.append((np.abs(d2) > 4.0 * np.abs(d2).mean(1, keepdims=True)).mean(1))

    def ac(W):
        d = W - W.mean(1, keepdims=True)
        den = (d * d).sum(1)
        return (d[:, :-1] * d[:, 1:]).sum(1) / np.where(den > 0, den, 1.0)

    a1, a2, a3 = ac(V), ac(V[:, :h]), ac(V[:, n - h:])
    f += [a1, a2, a3, np.log1p(np.abs(d1).max(1)), np.log1p(np.abs(d2).max(1))]
    return np.stack(f, 1)


def main():
    card = json.load(open(sys.argv[1]))
    del card
    recs_x, recs_y = records(sys.argv[2]), records(sys.argv[3])
    n = len(recs_x[0])
    X = np.frombuffer(b"".join(recs_x), dtype=np.uint8).reshape(-1, n)
    y = np.array([r[0] for r in recs_y], dtype=np.float64)
    Phi = feats(X.astype(np.float64))
    mu = Phi.mean(0)
    sd = Phi.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (Phi - mu) / sd
    A = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(F + 1)
    for _ in range(ITERS):
        s = np.clip(A @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        g = A.T @ (p - y) / len(y)
        g[:F] += LAM * w[:F]
        D = p * (1.0 - p)
        H = (A.T * D) @ A / len(y)
        for j in range(F):
            H[j, j] += LAM
        w -= np.linalg.solve(H, g)
    W = np.zeros((2, F), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W[1] = w[:F]
    b[1] = w[F]
    out = struct.pack("<4i", MAGIC, F, 2, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Hand-crafted anomaly features + logistic scoring: ./infer weights.bin in.rec N
 * Reads N variable-length byte records, computes 22 window features (must match train.py),
 * scores class 1 logit vs class 0 (=0), writes one output byte per record (4-byte LE length + byte).
 * Weights: int32 magic 0x46545231, F, C, 0; float32 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 22
#define MAGIC 0x46545231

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
    return (x > y) - (x < y);
}

static double ac(const double *v, int len) {
    if (len < 2) return 0.0;
    double m = 0.0;
    for (int i = 0; i < len; i++) m += v[i];
    m /= len;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < len - 1; i++) { num += (v[i] - m) * (v[i + 1] - m); den += (v[i] - m) * (v[i] - m); }
    return den > 0.0 ? num / den : 0.0;
}

static double zc(const double *v, int len, double m) {
    if (len < 2) return 0.0;
    int c = 0;
    for (int i = 0; i < len - 1; i++) if ((v[i] - m) * (v[i + 1] - m) < 0.0) c++;
    return (double)c / (len - 1);
}

/* scratch needs 4*n doubles */
static void features(const unsigned char *rec, int n, double *f, double *scratch) {
    double *v = scratch, *d1 = scratch + n, *d2 = scratch + 2 * n, *srt = scratch + 3 * n;
    for (int i = 0; i < n; i++) v[i] = ((double)rec[i] - 127.5) / 127.5;
    double m = 0.0, mn = 1e300, mx = -1e300;
    for (int i = 0; i < n; i++) { m += v[i]; if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    m /= n;
    f[0] = m; f[2] = mx - mn;
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (v[i] - m) * (v[i] - m);
    f[1] = sqrt(ss / n);
    for (int i = 0; i < n - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < n - 2; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double a1m = 0.0, a2m = 0.0, x1 = 0.0, x2 = 0.0;
    for (int i = 0; i < n - 1; i++) { a1m += fabs(d1[i]); if (fabs(d1[i]) > x1) x1 = fabs(d1[i]); }
    for (int i = 0; i < n - 2; i++) { a2m += fabs(d2[i]); if (fabs(d2[i]) > x2) x2 = fabs(d2[i]); }
    a1m /= (n - 1); a2m /= (n - 2);
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < n - 1; i++) s1 += (d1[i] - a1m) * (d1[i] - a1m);
    for (int i = 0; i < n - 2; i++) s2 += (d2[i] - a2m) * (d2[i] - a2m);
    f[3] = x1; f[4] = a1m; f[5] = sqrt(s1 / (n - 1));
    f[6] = x2; f[7] = a2m; f[8] = sqrt(s2 / (n - 2));
    double tot1 = 0.0, tot2 = 0.0;
    for (int i = 0; i < n; i++) { tot1 += v[i]; tot2 += v[i] * v[i]; }
    double c1 = 0.0, c2 = 0.0, bmd = 0.0, bsr = 0.0;
    for (int s = 1; s < n; s++) {
        c1 += v[s - 1]; c2 += v[s - 1] * v[s - 1];
        double mm1 = c1 / s, mm2 = (tot1 - c1) / (n - s);
        double dd = fabs(mm1 - mm2); if (dd > bmd) bmd = dd;
        double q1 = c2 / s - mm1 * mm1; if (q1 < 0.0) q1 = 0.0;
        double q2 = (tot2 - c2) / (n - s) - mm2 * mm2; if (q2 < 0.0) q2 = 0.0;
        double r = fabs(log((sqrt(q1) + 1e-9) / (sqrt(q2) + 1e-9)));
        if (r > bsr) bsr = r;
    }
    f[9] = bmd; f[10] = bsr;
    int h = n / 2;
    double z1 = zc(v, h, m), z2 = zc(v + n - h, h, m);
    f[11] = z1; f[12] = z2; f[13] = fabs(z1 - z2);
    memcpy(srt, v, sizeof(double) * n);
    qsort(srt, n, sizeof(double), cmpd);
    double med = (n % 2) ? srt[n / 2] : 0.5 * (srt[n / 2 - 1] + srt[n / 2]);
    double dm = 0.0;
    for (int i = 0; i < n; i++) if (fabs(v[i] - med) > dm) dm = fabs(v[i] - med);
    f[14] = dm;
    int k1 = 0, k2 = 0;
    for (int i = 0; i < n - 1; i++) if (fabs(d1[i]) > 4.0 * a1m) k1++;
    for (int i = 0; i < n - 2; i++) if (fabs(d2[i]) > 4.0 * a2m) k2++;
    f[15] = (double)k1 / (n - 1);
    f[16] = (double)k2 / (n - 2);
    f[17] = ac(v, n); f[18] = ac(v, h); f[19] = ac(v + n - h, h);
    f[20] = log1p(f[3]); f[21] = log1p(f[6]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != NF || C != 2 || nw != 16 + 4L * (2 * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *feat = malloc(sizeof(double) * NF);
    double *scratch = malloc(sizeof(double) * 4 * 65536);
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 3 || k > 65536) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        features(xi, (int)k, feat, scratch);
        double s0 = b[0], s1 = b[1];
        for (int j = 0; j < F; j++) {
            double sdj = sd[j]; if (fabs(sdj) < 1e-12) sdj = 1.0;
            s1 += (double)W[F + j] * (feat[j] - (double)mu[j]) / sdj;
        }
        out[0] = (s1 > s0) ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```