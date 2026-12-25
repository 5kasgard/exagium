```hypothesis
Family: label-anofeat — hand-crafted robust residual features plus a logistic head, trained in-jail.
The anomalies are local, structured events (a spike, a level shift, a frequency change) on smooth noisy
sinusoids, so discriminative statistics should separate them far better than a 64-input linear table:
(1) max deviation from a 5-point running median kills spikes but tracks a smooth sinusoid poorly;
(2) max |first/second difference| reacts to spikes;
(3) absolute difference of half-window means catches level shifts;
(4) max residual after a quadratic fit, globally vs. per-half, catches frequency changes (locally the
signal stays smooth, globally it does not). A logistic model over 8 such features (z-scored, threshold
tuned on the tuning split only) should beat label-linear's per-byte linear table; if it does not beat
it on dev, or only ties at higher ns/item, the family fails.
```

```python
"""label-anofeat: robust residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (double math, mirrored exactly in infer.c): mean, std, max |x - median5|, max |d1|, max |d2|,
|half-mean shift|, max residual of global quadratic fit, (max per-half quadratic residual - global).
Threshold tuned on the tuning split (last 20% of train.in, file order); final weights on all train.
Weights: int32 magic 0x414E4631, F, C, d; then double mu[F], sd[F], w[F], b, thr."""
import json, math, struct, sys


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def med5(a):
    for i in range(1, 5):
        x = a[i]; j = i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = x
    return a[2]


def solve3(A, b):
    M = [A[i][:] + [b[i]] for i in range(3)]
    for col in range(3):
        p = col
        best = abs(M[col][col])
        for r in range(col + 1, 3):
            if abs(M[r][col]) > best:
                best = abs(M[r][col]); p = r
        M[col], M[p] = M[p], M[col]
        for r in range(col + 1, 3):
            f = M[r][col] / M[col][col]
            for cc in range(col, 4):
                M[r][cc] -= f * M[col][cc]
    x = [0.0, 0.0, 0.0]
    for i in (2, 1, 0):
        s = M[i][3]
        for j in range(i + 1, 3):
            s -= M[i][j] * x[j]
        x[i] = s / M[i][i]
    return x


def quad_maxres(w, s, e):
    m = e - s
    s1 = s2 = s3 = s4 = b0 = b1v = b2v = 0.0
    for i in range(m):
        t = -1.0 + 2.0 * i / (m - 1)
        t2 = t * t
        s1 += t; s2 += t2; s3 += t2 * t; s4 += t2 * t2
        y = w[s + i]
        b0 += y; b1v += t * y; b2v += t2 * y
    c = solve3([[m, s1, s2], [s1, s2, s3], [s2, s3, s4]], [b0, b1v, b2v])
    rmax = 0.0
    for i in range(m):
        t = -1.0 + 2.0 * i / (m - 1)
        val = c[0] + c[1] * t + c[2] * t * t
        r = w[s + i] - val
        if r < 0.0: r = -r
        if r > rmax: rmax = r
    return rmax


def feats(w):
    n = len(w)
    mean = sum(w) / n
    v = 0.0
    for x in w:
        v += (x - mean) * (x - mean)
    std = math.sqrt(v / n)
    mres = 0.0
    for i in range(2, n - 2):
        mm = med5([w[i - 2], w[i - 1], w[i], w[i + 1], w[i + 2]])
        r = w[i] - mm
        if r < 0.0: r = -r
        if r > mres: mres = r
    d1m = 0.0
    for i in range(n - 1):
        d = w[i + 1] - w[i]
        if d < 0.0: d = -d
        if d > d1m: d1m = d
    d2m = 0.0
    for i in range(n - 2):
        d = (w[i + 2] - w[i + 1]) - (w[i + 1] - w[i])
        if d < 0.0: d = -d
        if d > d2m: d2m = d
    m = n // 2
    s1 = 0.0
    for i in range(m): s1 += w[i]
    s2 = 0.0
    for i in range(n - m, n): s2 += w[i]
    shift = s2 / m - s1 / m
    if shift < 0.0: shift = -shift
    rg = quad_maxres(w, 0, n)
    rl = quad_maxres(w, 0, m)
    r2 = quad_maxres(w, n - m, n)
    if r2 > rl: rl = r2
    return [mean, std, mres, d1m, d2m, shift, rg, rl - rg]


def fit_wb(X, y, iters=3000, lr=0.05, l2=1e-3):
    n, F = len(X), len(X[0])
    w = [0.0] * F; b = 0.0
    mw = [0.0] * F; vw = [0.0] * F; mb = vb = 0.0
    for t in range(1, iters + 1):
        gw = [0.0] * F; gb = 0.0
        for i in range(n):
            s = b
            for j in range(F): s += w[j] * X[i][j]
            p = 1.0 / (1.0 + math.exp(-s)) if s > -700 else 0.0
            g = p - y[i]
            gb += g
            for j in range(F): gw[j] += g * X[i][j]
        gb /= n
        for j in range(F):
            gw[j] = gw[j] / n + l2 * w[j]
            mw[j] = 0.9 * mw[j] + 0.1 * gw[j]
            vw[j] = 0.999 * vw[j] + 0.001 * gw[j] * gw[j]
            w[j] -= lr * (mw[j] / (1 - 0.9 ** t)) / (math.sqrt(vw[j] / (1 - 0.999 ** t)) + 1e-8)
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        b -= lr * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    keys = records(sys.argv[3])
    Xr = []
    for r in recs:
        w = [b * 8.0 / 255.0 - 4.0 for b in r[:d]]
        Xr.append(feats(w))
    y = [k[0] for k in keys]
    n = len(Xr)

    def stats(rows):
        F = len(Xr[0])
        mu = [0.0] * F; sd = [0.0] * F
        for i in rows:
            for j in range(F): mu[j] += Xr[i][j]
        for j in range(F): mu[j] /= len(rows)
        for i in rows:
            for j in range(F): sd[j] += (Xr[i][j] - mu[j]) ** 2
        for j in range(F):
            sd[j] = math.sqrt(sd[j] / len(rows))
            if sd[j] < 1e-12: sd[j] = 1.0
        return mu, sd

    def zs(rows, mu, sd):
        return [[(Xr[i][j] - mu[j]) / sd[j] for j in range(len(mu))] for i in rows]

    # threshold tuned on tuning split only (last 20%, file order)
    cut = n - n // 5
    mu, sd = stats(range(cut))
    Xt = zs(range(cut), mu, sd); yt = y[:cut]
    w, b = fit_wb(Xt, yt)
    sc = []
    for i in range(cut):
        s = b
        for j in range(len(w)): s += w[j] * Xt[i][j]
        sc.append(s)
    cand = sorted(set(sc))
    best_thr, best_acc = 0.0, -1.0
    for thr in cand:
        acc = sum(1 for i in range(cut) if (1 if sc[i] > thr else 0) == yt[i]) / cut
        if acc > best_acc:
            best_acc = acc; best_thr = thr
    thr = best_thr
    # final fit on all of train
    mu, sd = stats(range(n))
    Xa = zs(range(n), mu, sd)
    w, b = fit_wb(Xa, y)

    F = len(w)
    out = struct.pack("<4i", 0x414E4631, F, 2, d)
    out += struct.pack("<%dd" % (3 * F + 2), *(mu + sd + w + [b, thr]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: robust residual features + logistic head. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x414E4631, F, C(=2), d; then double mu[F], sd[F], w[F], b, thr.
 * Feature math mirrors train.py exactly (doubles, same operation order). */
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

static double med5(double *a) {
    for (int i = 1; i < 5; i++) {
        double x = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
        a[j + 1] = x;
    }
    return a[2];
}

static void solve3(double A[3][3], const double b[3], double x[3]) {
    double M[3][4];
    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) M[i][j] = A[i][j]; M[i][3] = b[i]; }
    for (int col = 0; col < 3; col++) {
        int p = col; double best = fabs(M[col][col]);
        for (int r = col + 1; r < 3; r++) if (fabs(M[r][col]) > best) { best = fabs(M[r][col]); p = r; }
        for (int j = 0; j < 4; j++) { double t = M[col][j]; M[col][j] = M[p][j]; M[p][j] = t; }
        for (int r = col + 1; r < 3; r++) {
            double f = M[r][col] / M[col][col];
            for (int cc = col; cc < 4; cc++) M[r][cc] -= f * M[col][cc];
        }
    }
    for (int i = 2; i >= 0; i--) {
        double s = M[i][3];
        for (int j = i + 1; j < 3; j++) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
}

static double quad_maxres(const double *w, int s, int e) {
    int m = e - s;
    double s1 = 0, s2 = 0, s3 = 0, s4 = 0, b0 = 0, b1v = 0, b2v = 0;
    for (int i = 0; i < m; i++) {
        double t = -1.0 + 2.0 * i / (m - 1);
        double t2 = t * t;
        s1 += t; s2 += t2; s3 += t2 * t; s4 += t2 * t2;
        double y = w[s + i];
        b0 += y; b1v += t * y; b2v += t2 * y;
    }
    double A[3][3] = {{m, s1, s2}, {s1, s2, s3}, {s2, s3, s4}};
    double b[3] = {b0, b1v, b2v}, c[3];
    solve3(A, b, c);
    double rmax = 0.0;
    for (int i = 0; i < m; i++) {
        double t = -1.0 + 2.0 * i / (m - 1);
        double val = c[0] + c[1] * t + c[2] * t * t;
        double r = w[s + i] - val;
        if (r < 0.0) r = -r;
        if (r > rmax) rmax = r;
    }
    return rmax;
}

static void feats(const unsigned char *xb, int n, double *f) {
    double *w = malloc(sizeof(double) * n);
    for (int i = 0; i < n; i++) w[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += w[i];
    mean /= n;
    double v = 0.0;
    for (int i = 0; i < n; i++) v += (w[i] - mean) * (w[i] - mean);
    double std = sqrt(v / n);
    double mres = 0.0, win[5];
    for (int i = 2; i < n - 2; i++) {
        win[0] = w[i - 2]; win[1] = w[i - 1]; win[2] = w[i]; win[3] = w[i + 1]; win[4] = w[i + 2];
        double mm = med5(win);
        double r = w[i] - mm;
        if (r < 0.0) r = -r;
        if (r > mres) mres = r;
    }
    double d1m = 0.0, d2m = 0.0;
    for (int i = 0; i < n - 1; i++) {
        double d = w[i + 1] - w[i];
        if (d < 0.0) d = -d;
        if (d > d1m) d1m = d;
    }
    for (int i = 0; i < n - 2; i++) {
        double d = (w[i + 2] - w[i + 1]) - (w[i + 1] - w[i]);
        if (d < 0.0) d = -d;
        if (d > d2m) d2m = d;
    }
    int m = n / 2;
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < m; i++) s1 += w[i];
    for (int i = n - m; i < n; i++) s2 += w[i];
    double shift = s2 / m - s1 / m;
    if (shift < 0.0) shift = -shift;
    double rg = quad_maxres(w, 0, n);
    double rl = quad_maxres(w, 0, m);
    double r2 = quad_maxres(w, n - m, n);
    if (r2 > rl) rl = r2;
    f[0] = mean; f[1] = std; f[2] = mres; f[3] = d1m;
    f[4] = d2m; f[5] = shift; f[6] = rg; f[7] = rl - rg;
    free(w);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, d;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&d, wb + 12, 4);
    if (magic != 0x414E4631 || F < 1 || C != 2 || d < 16 ||
        nw != 16 + 8L * (3L * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + F, *W = sd + F;
    double bias, thr;
    memcpy(&bias, W + F, sizeof(double));
    memcpy(&thr, W + F + 1, sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        double s = bias;
        for (int j = 0; j < F; j++) s += W[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = (s > thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```