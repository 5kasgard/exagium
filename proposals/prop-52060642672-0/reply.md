```hypothesis
Family "featstat-mlp": hand-crafted statistical features of the 64-sample window (diff stats, max |second difference| for spikes, max prefix/suffix mean gap for level shifts, first- vs second-half diff/energy asymmetry for frequency changes, moving-average and linear-trend residuals, half-window correlation), standardized and fed to a small ReLU MLP (H=16) trained with balanced class weights, then a deterministic bias calibration on the training set to re-center the 0.5 threshold for raw accuracy. The three injected anomaly types (spike, level shift, frequency change) are each nearly linearly separable in these features, so a cheap ~25-feature model should approach feat-mlp accuracy (0.986) at a few thousand instructions per item — beating label-linear (0.9595) by a wide margin at comparable cost. Failure mode: if calibration over-fits the train prior (0.0948 vs dev 0.105) or the C feature reimplementation drifts, dev accuracy could fall below label-linear; that would falsify the approach.
```

```python
"""featstat-mlp: statistical window features + small ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
24 features per window (see features()), standardized; balanced-weight cross-entropy; Adam; bias calibrated
on train accuracy. Format: int32 magic 0x31465341, d, F(=24), H, C; float32 mu[F], sd[F], W1[F*H], b1[H],
W2[H*C], b2[C]. infer.c recomputes the same features in C."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 16, 3e-3, 1e-4, 64, 200
MAGIC = 0x31465341


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    v = (B.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = v.shape
    diff = np.diff(v, axis=1)          # (n, d-1)
    d2 = np.diff(diff, axis=1)         # (n, d-2)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)
    tot = cs[:, -1]
    idx = np.arange(d)
    f = [v.mean(1), v.std(1), v.max(1), v.min(1),
         diff.mean(1), diff.std(1), diff.max(1), diff.min(1),
         np.abs(diff).max(1), np.abs(d2).max(1), np.abs(d2).mean(1), d2.std(1)]
    s = np.arange(1, d)
    left = cs[:, 1:d] / s
    right = (tot[:, None] - cs[:, 1:d]) / (d - s)
    f.append(np.abs(left - right).max(1))
    h, q, h3 = d // 2, d // 4, d - d // 4
    f.append(v[:, h:].mean(1) - v[:, :h].mean(1))
    f.append(v[:, h3:].mean(1) - v[:, :h3].mean(1))
    f.append(v[:, q:].mean(1) - v[:, :q].mean(1))
    ad = np.abs(diff)
    f.append(ad[:, h:].mean(1) - ad[:, :h].mean(1))
    f.append(diff[:, h:].std(1) - diff[:, :h].std(1))
    h2 = (d - 2) // 2
    f.append((d2[:, h2:] ** 2).mean(1) - (d2[:, :h2] ** 2).mean(1))
    lo = np.maximum(idx - 2, 0)
    hi = np.minimum(idx + 2, d - 1)
    m = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)[None, :]
    f.append(np.abs(v - m).max(1))
    jm = (d - 1) / 2.0
    varj = ((idx - jm) ** 2).sum()
    bcoef = ((v - v.mean(1, keepdims=True)) * (idx - jm)[None, :]).sum(1) / varj
    r = v - (v.mean(1, keepdims=True) + bcoef[:, None] * (idx - jm)[None, :])
    f.append(np.abs(r).max(1))
    f.append(r.std(1))
    a = v[:, :h] - v[:, :h].mean(1, keepdims=True)
    b = v[:, h:] - v[:, h:].mean(1, keepdims=True)
    num = (a * b).sum(1)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12
    f.append(num / den)
    f.append((diff[:, h:] ** 2).mean(1) - (diff[:, :h] ** 2).mean(1))
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Fraw = features(X)
    mu, sd = Fraw.mean(0), Fraw.std(0)
    sd[sd < 1e-8] = 1.0
    Z = ((Fraw - mu) / sd).astype(np.float32)
    F = Z.shape[1]
    np_ = int((y == 1).sum())
    wp = float(n - np_) / max(np_, 1)
    w = np.where(y == 1, wp, 1.0).astype(np.float64)
    wsum = w.sum()
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    yy64 = y.copy()
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy, ww = Z[idx], yy64[idx], w[idx]
            a = z @ W1 + b1
            hact = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * ww[:, None] / wsum).astype(np.float32)

            g = sg(hact @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    # calibrate class-1 bias for raw accuracy on the training set
    a = Z @ W1 + b1
    hact = np.maximum(a, 0)
    S = hact @ W2 + b2
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    p1 = P[:, 1]
    deltas = np.unique(np.concatenate([np.quantile(p1, np.linspace(0.0, 1.0, 2001)), [0.0]]))
    accs = [(((p1 + dl) > 0.5) == (y == 1)).mean() for dl in deltas]
    b2[1] += deltas[int(np.argmax(accs))]
    out = struct.pack("<6i", MAGIC, d, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featstat-mlp: ./infer weights.bin in.rec N
 * Recomputes the 24 statistical window features (see train.py), standardizes, applies the ReLU MLP,
 * and writes the argmax class byte per record. Format: int32 magic 0x31465341, d, F, H, C;
 * float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAXD 4096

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

static double mean_rng(const double *v, int a, int b) { /* [a, b) */
    double s = 0; for (int j = a; j < b; j++) s += v[j];
    return s / (b - a);
}

static void features(const unsigned char *bb, int d, double *f) {
    double v[MAXD], df[MAXD], d2[MAXD], cs[MAXD + 1];
    for (int j = 0; j < d; j++) v[j] = ((double)bb[j] - 127.5) * (8.0 / 255.0);
    cs[0] = 0.0;
    for (int j = 0; j < d; j++) cs[j + 1] = cs[j] + v[j];
    int nd = d - 1, n2 = d - 2;
    for (int j = 0; j < nd; j++) df[j] = v[j + 1] - v[j];
    for (int j = 0; j < n2; j++) d2[j] = df[j + 1] - df[j];
    double tot = cs[d];
    double mean = tot / d, m2 = 0.0;
    for (int j = 0; j < d; j++) m2 += (v[j] - mean) * (v[j] - mean);
    f[0] = mean; f[1] = sqrt(m2 / d);
    double mx = v[0], mn = v[0];
    for (int j = 1; j < d; j++) { if (v[j] > mx) mx = v[j]; if (v[j] < mn) mn = v[j]; }
    f[2] = mx; f[3] = mn;
    double dm = 0.0; for (int j = 0; j < nd; j++) dm += df[j]; dm /= nd;
    double dv = 0.0; for (int j = 0; j < nd; j++) dv += (df[j] - dm) * (df[j] - dm);
    dv = sqrt(dv / nd);
    double dx = df[0], dn = df[0], da = 0.0;
    for (int j = 0; j < nd; j++) {
        if (df[j] > dx) dx = df[j];
        if (df[j] < dn) dn = df[j];
        if (fabs(df[j]) > da) da = fabs(df[j]);
    }
    f[4] = dm; f[5] = dv; f[6] = dx; f[7] = dn; f[8] = da;
    double a2 = 0.0, s2 = 0.0, sm = 0.0;
    for (int j = 0; j < n2; j++) {
        if (fabs(d2[j]) > a2) a2 = fabs(d2[j]);
        s2 += fabs(d2[j]); sm += d2[j] * d2[j];
    }
    double d2m = s2 / n2, d2v = 0.0;
    for (int j = 0; j < n2; j++) d2v += (d2[j] - sm / n2) * (d2[j] - sm / n2);
    f[9] = a2; f[10] = s2 / n2; f[11] = sqrt(d2v / n2);
    double best = 0.0;
    for (int s = 1; s < d; s++) {
        double L = cs[s] / s, R = (tot - cs[s]) / (d - s);
        double a = fabs(L - R);
        if (a > best) best = a;
    }
    f[12] = best;
    int h = d / 2, q = d / 4, h3 = d - d / 4;
    f[13] = mean_rng(v, h, d) - mean_rng(v, 0, h);
    f[14] = mean_rng(v, h3, d) - mean_rng(v, 0, h3);
    f[15] = mean_rng(v, q, d) - mean_rng(v, 0, q);
    double ad1 = 0.0, ad2 = 0.0;
    for (int j = 0; j < h; j++) ad1 += fabs(df[j]);
    for (int j = h; j < nd; j++) ad2 += fabs(df[j]);
    f[16] = ad2 / (nd - h) - ad1 / h;
    double m1 = mean_rng(df, 0, h), m2h = mean_rng(df, h, nd);
    double v1 = 0.0, v2 = 0.0;
    for (int j = 0; j < h; j++) v1 += (df[j] - m1) * (df[j] - m1);
    for (int j = h; j < nd; j++) v2 += (df[j] - m2h) * (df[j] - m2h);
    f[17] = sqrt(v2 / (nd - h)) - sqrt(v1 / h);
    int h2 = n2 / 2;
    double e1 = 0.0, e2 = 0.0;
    for (int j = 0; j < h2; j++) e1 += d2[j] * d2[j];
    for (int j = h2; j < n2; j++) e2 += d2[j] * d2[j];
    f[18] = e2 / (n2 - h2) - e1 / h2;
    double bm = 0.0;
    for (int j = 0; j < d; j++) {
        int lo = j - 2 < 0 ? 0 : j - 2;
        int hi = j + 2 > d - 1 ? d - 1 : j + 2;
        double m = (cs[hi + 1] - cs[lo]) / (hi - lo + 1);
        double a = fabs(v[j] - m);
        if (a > bm) bm = a;
    }
    f[19] = bm;
    double jm = (d - 1) / 2.0, varj = 0.0, cov = 0.0;
    for (int j = 0; j < d; j++) { double t = j - jm; varj += t * t; cov += v[j] * t; }
    double bc = cov / varj;
    double rmax = 0.0, rsum = 0.0, r2 = 0.0;
    for (int j = 0; j < d; j++) {
        double r = v[j] - mean - bc * (j - jm);
        if (fabs(r) > rmax) rmax = fabs(r);
        rsum += r; r2 += r * r;
    }
    f[20] = rmax;
    double rm = rsum / d;
    double rv = 0.0; for (int j = 0; j < d; j++) { double r = v[j] - mean - bc * (j - jm); rv += (r - rm) * (r - rm); }
    f[21] = sqrt(rv / d);
    double am = mean_rng(v, 0, h), bmv = mean_rng(v, h, d);
    double num = 0.0, da = 0.0, db = 0.0;
    for (int j = 0; j < h; j++) { double a = v[j] - am; num += a * (v[j + h] - bmv); da += a * a; }
    for (int j = h; j < d; j++) { double b = v[j] - bmv; db += b * b; }
    f[22] = num / (sqrt(da * db) + 1e-12);
    double g1 = 0.0, g2 = 0.0;
    for (int j = 0; j < h; j++) g1 += df[j] * df[j];
    for (int j = h; j < nd; j++) g2 += df[j] * df[j];
    f[23] = g2 / (nd - h) - g1 / h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x31465341) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (F != 24 || d < 8 || d > MAXD || H < 1 || C != 2 ||
        nw != 24L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 6), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[24], acc[256], s[2];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int uu = 0; uu < H; uu++) acc[uu] = b1[uu];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            const float *wr = W1 + (long)j * H;
            for (int uu = 0; uu < H; uu++) acc[uu] += z * wr[uu];
        }
        s[0] = b2[0]; s[1] = b2[1];
        for (int uu = 0; uu < H; uu++) {
            double hact = acc[uu] > 0.0 ? acc[uu] : 0.0;
            s[0] += hact * W2[(long)uu * C];
            s[1] += hact * W2[(long)uu * C + 1];
        }
        best = s[1] > s[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```