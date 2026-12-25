```hypothesis
Family: label-feat-logit — hand-crafted time-series anomaly features (per-position z-scored bytes, first/second-difference energies, half/quarter level shifts, linear-detrend residuals, Goertzel band energies at 6 frequencies) fed to L2-regularized logistic regression trained by deterministic Newton/IRLS in closed form.
Why: the three injected anomaly types (spike ⇒ huge |d2|; level shift ⇒ half-mean gap; frequency change ⇒ spectral energy shift) are each almost linearly separable in these features, unlike raw-byte tables which must learn them implicitly; Newton converges in a few steps, so training is fast and fully deterministic (same-machine LAPACK, fixed data).
Cost: ~84 features per 64-byte window, one dot product — comparable to label-linear per item.
Falsification: if dev accuracy does not exceed label-linear's (and cost per item is not lower), the feature family does not capture the anomaly modes better than an end-to-end table.
```
```python
"""label-feat-logit: hand-crafted anomaly features + L2 logistic regression (Newton/IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (computed on raw 64 bytes, then column z-scored):
  0..63 raw byte value
  mean, std, mean|x-mean|, max, min
  mean|d1|, max|d1|, mean|d2|, max|d2|
  |mean(half1)-mean(half2)|, max adjacent quarter-mean diff
  detrend residual max|.|, mean|.|
  mean(d2^2)/(var+eps)
  log1p(P_k) for k=1..6, P_k = (sum x cos)^2 + (sum x sin)^2
Weights: int32 magic 0x414E4C31, d, F, C; float32 fmu[F], fsd[F], W[F][C], b[C].
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LAM = 1.0
ITERS = 20
NF = 6
F = 64 + 5 + 4 + 2 + 1 + NF  # 84


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n, 64) uint8
    x = X.astype(np.float64)
    n, d = x.shape
    m = x.mean(1)
    xc = x - m[:, None]
    sd = x.std(1)
    out = np.empty((n, F))
    out[:, :d] = x
    col = d
    out[:, col] = m; col += 1
    out[:, col] = sd; col += 1
    out[:, col] = np.abs(xc).mean(1); col += 1
    out[:, col] = x.max(1); col += 1
    out[:, col] = x.min(1); col += 1
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    out[:, col] = np.abs(d1).mean(1); col += 1
    out[:, col] = np.abs(d1).max(1); col += 1
    out[:, col] = np.abs(d2).mean(1); col += 1
    out[:, col] = np.abs(d2).max(1); col += 1
    h = d // 2
    out[:, col] = np.abs(x[:, :h].mean(1) - x[:, h:].mean(1)); col += 1
    q = d // 4
    qm = x.reshape(n, 4, q).mean(2)
    out[:, col] = np.abs(np.diff(qm, axis=1)).max(1); col += 1
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    sl = (xc * tc).sum(1) / (tc * tc).sum()
    resid = xc - sl[:, None] * tc
    out[:, col] = np.abs(resid).max(1); col += 1
    out[:, col] = np.abs(resid).mean(1); col += 1
    var = sd * sd
    out[:, col] = (d2 * d2).mean(1) / (var + 1e-9); col += 1
    ang = 2.0 * math.pi * np.outer(t, np.arange(1, NF + 1)) / d
    cos, sin = np.cos(ang), np.sin(ang)  # (64, NF)
    a = xc @ cos
    b = xc @ sin
    P = a * a + b * b
    out[:, col:col + NF] = np.log1p(P)
    col += NF
    assert col == F
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Z = feats(X)
    fmu = Z.mean(0)
    fsd = Z.std(0)
    fsd = np.where(fsd > 0, fsd, 1.0)
    Zs = (Z - fmu) / fsd
    A = np.concatenate([Zs, np.ones((n, 1))], axis=1)  # bias last
    M = A.shape[1]
    rng = np.random.default_rng(SEED)
    w = np.zeros(M)
    Y = np.eye(C)[y][:, 1] if C == 2 else None  # binary target in {0,1}
    # multinomial-capable via one Newton per binary case; here C==2
    for _ in range(ITERS):
        s = A @ w
        p = 1.0 / (1.0 + np.exp(-s))
        g = A.T @ (p - Y) + LAM * w
        g[-1] -= LAM * w[-1]
        r = p * (1.0 - p)
        H = (A * r[:, None]).T @ A + LAM * np.eye(M)
        H[-1, -1] -= LAM
        step = np.linalg.solve(H + 1e-9 * np.eye(M), g)
        w = w - step
    W = np.zeros((F, C))
    b = np.zeros(C)
    # binary: score1 - score0 = s ; set W[:,1] = coef, W[:,0]=0, b1 = intercept
    W[:, 1] = w[:-1]
    b[1] = w[-1]
    out = struct.pack("<4i", 0x414E4C31, d, F, C)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-feat-logit: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted features per 64-byte window and applies the
 * exported logistic weights. Output: one byte per record, the argmax class.
 * Format: int32 magic 0x414E4C31, d, F, C; float32 fmu[F], fsd[F], W[F][C], b[C]. */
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define NF 6

static void compute_feats(const unsigned char *xb, int d, double *f) {
    double x[512];
    double m = 0.0;
    for (int i = 0; i < d; i++) { x[i] = (double)xb[i]; m += x[i]; }
    m /= d;
    double var = 0.0, aabs = 0.0, mx = x[0], mn = x[0];
    for (int i = 0; i < d; i++) {
        double c = x[i] - m;
        var += c * c; aabs += fabs(c);
        if (x[i] > mx) mx = x[i];
        if (x[i] < mn) mn = x[i];
    }
    var /= d; aabs /= d;
    double sd = sqrt(var);
    int col = 0;
    for (int i = 0; i < d; i++) f[col++] = x[i];
    f[col++] = m; f[col++] = sd; f[col++] = aabs; f[col++] = mx; f[col++] = mn;
    double ad1 = 0, md1 = 0, ad2 = 0, md2 = 0, e2 = 0;
    for (int i = 0; i + 1 < d; i++) {
        double v = fabs(x[i + 1] - x[i]);
        ad1 += v; if (v > md1) md1 = v;
    }
    for (int i = 0; i + 2 < d; i++) {
        double v = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        ad2 += v; if (v > md2) md2 = v; e2 += v * v;
    }
    ad1 /= (d - 1); ad2 /= (d - 2); e2 /= (d - 2);
    f[col++] = ad1; f[col++] = md1; f[col++] = ad2; f[col++] = md2;
    int h = d / 2;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < h; i++) m1 += x[i];
    for (int i = h; i < d; i++) m2 += x[i];
    m1 /= h; m2 /= (d - h);
    f[col++] = fabs(m1 - m2);
    int q = d / 4;
    double qm[4];
    for (int j = 0; j < 4; j++) {
        double s = 0;
        for (int i = 0; i < q; i++) s += x[j * q + i];
        qm[j] = s / q;
    }
    double mq = 0;
    for (int j = 0; j < 3; j++) { double v = fabs(qm[j + 1] - qm[j]); if (v > mq) mq = v; }
    f[col++] = mq;
    /* linear detrend: resid = x - (m + slope*(t - tmean)) */
    double tm = (d - 1) / 2.0;
    double stt = 0, stx = 0;
    for (int i = 0; i < d; i++) { double tc = i - tm; stt += tc * tc; stx += tc * (x[i] - m); }
    double sl = stx / stt;
    double rmax = 0, ra = 0;
    for (int i = 0; i < d; i++) {
        double r = fabs((x[i] - m) - sl * (i - tm));
        if (r > rmax) rmax = r;
        ra += r;
    }
    ra /= d;
    f[col++] = rmax; f[col++] = ra;
    f[col++] = e2 / (var + 1e-9);
    for (int k = 1; k <= NF; k++) {
        double a = 0, b = 0;
        for (int i = 0; i < d; i++) {
            double ang = 2.0 * M_PI * k * i / d;
            a += (x[i] - m) * cos(ang);
            b += (x[i] - m) * sin(ang);
        }
        f[col++] = log1p(a * a + b * b);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x414E4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 512 || F < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(wb + 16);
    const float *fsd = fmu + F;
    const float *W = fsd + F;
    const float *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feats(xi, d, f);
        for (int c = 0; c < C; c++) s[c] = bb[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)fmu[j]) / (double)fsd[j];
            for (int c = 0; c < C; c++) s[c] += z * (double)W[(long)j * C + c];
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = c;
        out1 = (unsigned char)best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```