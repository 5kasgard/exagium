```hypothesis
Family: label-resmlp — a "spectral + residual" feature extractor feeding a 16-unit ReLU MLP.
The anomalies are structured (spike, level shift, frequency change) on noisy sinusoids, so instead of
learning raw bytes, train.py computes 12 interpretable features per window: a 64-point DFT done by an
explicit complex-rotation recurrence (power ratios of the top two bins, dominant bin index), a 4-parameter
harmonic regression (DC, slope, sin/cos at the dominant bin) solved by 4x4 Gaussian elimination with
partial pivoting, and residual statistics (max/sd, max/sd_y, first-half vs second-half mean shift, CUSUM
peak, residual sd ratio) plus mean, sd, and lag-1 autocorrelation. A spike makes max|res| explode, a level
shift peaks the CUSUM and half-mean features, a frequency change moves the dominant bin and lowers r1+r2.
infer.c recomputes the identical features in C (double precision, same formulas), so the exported MLP
weights are only ~3 KB and inference is a few matrix-vector products on 12 features plus one 64-sample
DFT: expected ~0.97-0.99 dev accuracy at well under feat-mlp's 494k instructions/item.
It fails if the anomaly shapes are not separable in these features (dev accuracy near the 0.905 floor).
```

```python
"""label-resmlp: spectral + residual features (64-sample windows) -> 16-unit ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window (mirrored exactly in infer.c):
  DFT by explicit complex rotation over bins 0..31; power ratios r1, r2 of top two bins (bin 0 excluded),
  dominant bin index ktop/31; 4-parameter least squares fit [1, t, cos, sin @ ktop] via normal equations
  + Gaussian elimination with partial pivoting; residual stats (max|res|/sd_res, max|res|/sd_y,
  |mean(res 1st half)-mean(res 2nd half)|/sd_y, max|cumsum(res)|/(sd_y*8), sd_res/sd_y);
  mean/4, sd/4, lag-1 autocorrelation.
Weights: int32 magic 0x524D4C31, d, F, H, C; float64 mu[F], sd[F];
  float32 W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x524D4C31
F = 12


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def solve4(A, b):
    A = [row[:] for row in A]
    b = list(b)
    for col in range(4):
        p = col
        for r in range(col + 1, 4):
            if abs(A[r][col]) > abs(A[p][col]):
                p = r
        if p != col:
            A[col], A[p] = A[p], A[col]
            b[col], b[p] = b[p], b[col]
        d = A[col][col]
        if abs(d) < 1e-12:
            d = 1e-12 if d >= 0 else -1e-12
        for r in range(col + 1, 4):
            m = A[r][col] / d
            for j in range(col, 4):
                A[r][j] -= m * A[col][j]
            b[r] -= m * b[col]
    x = [0.0] * 4
    for r in (3, 2, 1, 0):
        s = b[r]
        for j in range(r + 1, 4):
            s -= A[r][j] * x[j]
        x[r] = s / A[r][r]
    return x


def features(X):
    Y = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n = Y.shape[0]
    KB = 32
    delta = -2.0 * np.pi * np.arange(KB) / 64.0
    cw, sw = np.cos(delta), np.sin(delta)
    C = np.ones((n, KB))
    S = np.zeros((n, KB))
    re = np.zeros((n, KB))
    im = np.zeros((n, KB))
    for i in range(64):
        yi = Y[:, i:i + 1]
        re += yi * C
        im += yi * S
        C, S = C * cw - S * sw, S * cw + C * sw
    P = re * re + im * im
    tot = P.sum(1, keepdims=True) + 1e-300
    Pk = P[:, 1:] / tot
    ktop = Pk.argmax(1) + 1
    r1 = Pk.max(1)
    Pk2 = Pk.copy()
    Pk2[np.arange(n), ktop - 1] = -1.0
    r2 = Pk2.max(1)
    m = Y.mean(1)
    v = Y.var(1)
    ysd = np.sqrt(v) + 1e-9
    lag = (Y[:, 1:] * Y[:, :-1]).mean(1)
    ac = (lag - m * m) / (v + 1e-12)
    ii = np.arange(64)
    t = (ii - 31.5) / 31.5
    ang = 2.0 * np.pi * ktop[:, None] * ii[None, :] / 64.0
    c0 = np.ones((n, 64))
    c1 = np.broadcast_to(t, (n, 64))
    c2 = np.cos(ang)
    c3 = np.sin(ang)
    cols = [c0, c1, c2, c3]
    G = np.zeros((n, 4, 4))
    b = np.zeros((n, 4))
    for a in range(4):
        for c in range(4):
            G[:, a, c] = (cols[a] * cols[c]).mean(1)
        b[:, a] = (cols[a] * Y).mean(1)
    coef = np.zeros((n, 4))
    for r in range(n):
        coef[r] = solve4([list(G[r, 0]), list(G[r, 1]), list(G[r, 2]), list(G[r, 3])], list(b[r]))
    res = Y - (cols[0] * coef[:, 0:1] + cols[1] * coef[:, 1:2] + cols[2] * coef[:, 2:3] + cols[3] * coef[:, 3:4])
    rsd = res.std(1) + 1e-9
    rmax = np.abs(res).max(1)
    half = np.abs(res[:, :32].mean(1) - res[:, 32:].mean(1))
    cus = np.abs(np.cumsum(res, 1)).max(1)
    return np.stack([
        m / 4.0,
        np.sqrt(v) / 4.0,
        ac,
        r1,
        r2,
        r1 + r2,
        ktop / 31.0,
        rmax / rsd,
        rmax / ysd,
        half / ysd,
        cus / (np.sqrt(v) * 8.0 + 1e-9),
        rsd / ysd,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = features(X)
    mu = Fv.mean(0)
    sd = Fv.std(0)
    sd[sd < 1e-12] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    tstep = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S_):
                S_ = S_ - S_.max(axis=1, keepdims=True)
                Pm = np.exp(S_)
                Pm /= Pm.sum(axis=1, keepdims=True)
                Pm[np.arange(len(yy)), yy] -= 1.0
                return (Pm / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9
                m_ += 0.1 * gr
                v_ *= 0.999
                v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** tstep)) / (np.sqrt(v_ / (1 - 0.999 ** tstep)) + 1e-8)
    out = struct.pack("<5i", MAGIC, X.shape[1], F, H, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resmlp: ./infer weights.bin in.rec N
 * Recomputes the 12 spectral+residual features of train.py in double precision, then a
 * 16-unit ReLU MLP; output is one byte (argmax class, first max wins).
 * Weights: int32 magic 0x524D4C31, d, F, H, C; float64 mu[F], sd[F];
 * float32 W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define MAGIC 0x524D4C31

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

static void solve4(double A[4][4], double b[4], double x[4]) {
    for (int col = 0; col < 4; col++) {
        int p = col;
        for (int r = col + 1; r < 4; r++)
            if (fabs(A[r][col]) > fabs(A[p][col])) p = r;
        if (p != col) {
            for (int j = 0; j < 4; j++) { double t = A[col][j]; A[col][j] = A[p][j]; A[p][j] = t; }
            double t = b[col]; b[col] = b[p]; b[p] = t;
        }
        double d = A[col][col];
        if (fabs(d) < 1e-12) d = d >= 0 ? 1e-12 : -1e-12;
        for (int r = col + 1; r < 4; r++) {
            double m = A[r][col] / d;
            for (int j = col; j < 4; j++) A[r][j] -= m * A[col][j];
            b[r] -= m * b[col];
        }
    }
    for (int r = 3; r >= 0; r--) {
        double s = b[r];
        for (int j = r + 1; j < 4; j++) s -= A[r][j] * x[j];
        x[r] = s / A[r][r];
    }
}

static void features(const unsigned char *xb, double *f) {
    double y[64];
    for (int i = 0; i < 64; i++) y[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0);
    const int KB = 32;
    double cw[32], sw[32], c[32], s[32], re[32], im[32], P[32];
    for (int k = 0; k < KB; k++) {
        double dlt = -2.0 * M_PI * k / 64.0;
        cw[k] = cos(dlt); sw[k] = sin(dlt);
        c[k] = 1.0; s[k] = 0.0; re[k] = 0.0; im[k] = 0.0;
    }
    for (int i = 0; i < 64; i++) {
        for (int k = 0; k < KB; k++) { re[k] += y[i] * c[k]; im[k] += y[i] * s[k]; }
        for (int k = 0; k < KB; k++) {
            double nc = c[k] * cw[k] - s[k] * sw[k], ns = s[k] * cw[k] + c[k] * sw[k];
            c[k] = nc; s[k] = ns;
        }
    }
    double tot = 0.0;
    for (int k = 0; k < KB; k++) { P[k] = re[k] * re[k] + im[k] * im[k]; tot += P[k]; }
    tot += 1e-300;
    int ktop = 1; double r1 = -1.0;
    for (int k = 1; k < 32; k++) { double q = P[k] / tot; if (q > r1) { r1 = q; ktop = k; } }
    double r2 = -1.0;
    for (int k = 1; k < 32; k++) { if (k == ktop) continue; double q = P[k] / tot; if (q > r2) r2 = q; }
    double m = 0.0;
    for (int i = 0; i < 64; i++) m += y[i];
    m /= 64.0;
    double v = 0.0;
    for (int i = 0; i < 64; i++) { double d0 = y[i] - m; v += d0 * d0; }
    v /= 64.0;
    double ysd = sqrt(v) + 1e-9;
    double lag = 0.0;
    for (int i = 0; i < 63; i++) lag += y[i] * y[i + 1];
    lag /= 63.0;
    double ac = (lag - m * m) / (v + 1e-12);
    double A[64][4], G[4][4] = {{0}}, b[4] = {0}, coef[4];
    for (int i = 0; i < 64; i++) {
        A[i][0] = 1.0;
        A[i][1] = (i - 31.5) / 31.5;
        double th = 2.0 * M_PI * ktop * i / 64.0;
        A[i][2] = cos(th); A[i][3] = sin(th);
    }
    for (int a = 0; a < 4; a++) {
        for (int cc = 0; cc < 4; cc++) {
            double s2 = 0.0;
            for (int i = 0; i < 64; i++) s2 += A[i][a] * A[i][cc];
            G[a][cc] = s2 / 64.0;
        }
        double s2 = 0.0;
        for (int i = 0; i < 64; i++) s2 += A[i][a] * y[i];
        b[a] = s2 / 64.0;
    }
    solve4(G, b, coef);
    double rs = 0.0, rs2 = 0.0, rmax = 0.0, cus = 0.0, cs = 0.0;
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < 64; i++) {
        double r = y[i] - (coef[0] * A[i][0] + coef[1] * A[i][1] + coef[2] * A[i][2] + coef[3] * A[i][3]);
        rs += r; rs2 += r * r; cs += r;
        double ar = fabs(r);
        if (ar > rmax) rmax = ar;
        if (fabs(cs) > cus) cus = fabs(cs);
        if (i < 32) h1 += r; else h2 += r;
    }
    double rsd = sqrt(rs2 / 64.0 - (rs / 64.0) * (rs / 64.0)) + 1e-9;
    double half = fabs(h1 / 32.0 - h2 / 32.0);
    f[0] = m / 4.0;
    f[1] = sqrt(v) / 4.0;
    f[2] = ac;
    f[3] = r1;
    f[4] = r2;
    f[5] = r1 + r2;
    f[6] = ktop / 31.0;
    f[7] = rmax / rsd;
    f[8] = rmax / ysd;
    f[9] = half / ysd;
    f[10] = cus / (sqrt(v) * 8.0 + 1e-9);
    f[11] = rsd / ysd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[5];
    memcpy(hd, wb, sizeof hd);
    if (hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 12 || C < 2 || C > 256 || H < 1 || H > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 20L + 16L * F + 4L * ((long)F * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 20);
    const double *sd = mu + F;
    const float *W1 = (const float *)(sd + F);
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[12], z[12];
    float acc[H], sc[C];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, fv);
        for (int j = 0; j < F; j++) z[j] = (fv[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += z[j] * W1[(long)j * H + u];
            acc[u] = (float)(a > 0.0 ? a : 0.0);
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += acc[u] * W2[(long)u * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```