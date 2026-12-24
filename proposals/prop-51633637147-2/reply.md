```hypothesis
Family: label-fourier-residual — hand-crafted spectral/residual features (per-byte-decoded 64-sample windows) + L2 logistic regression.
Why: the anomalies are parametric waveform events (±8sd spike, +6sd level shift, frequency change) on smooth noisy sinusoids. A linear model on raw bytes must learn sinusoid shapes from scratch; instead we decode to floats and extract 8 physics-aware features: max/rms residual after best single-sinusoid LS fit (spike, freq change), half-mean gap (level shift), max first/second difference, dominant-period mismatch between halves, amplitude mismatch, max z-score. A weighted logistic head on these should beat label-linear (which sees only z-scored bytes) because the features are near-sufficient statistics for all three anomaly types, and it also cuts inference cost (3 small LS fits vs 64x256 table lookups is comparable, and features are only 8 numbers).
Falsification: if dev accuracy of the feature+logit model is <= label-linear's dev accuracy, the injected anomalies are not captured by single-sinusoid residuals/half-window spectra and the family fails.
Determinism: no RNG anywhere (closed-form features, full-batch Adam on fixed data); train twice gives byte-identical weights.
```

```python
"""label-fourier-residual: hand-crafted spectral/residual features + weighted logistic regression
for anomaly windows (64 byte samples of noisy sinusoids; spikes, level shifts, frequency changes).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, stdlib+numpy)
Decode x -> v = x/255*8-4. Features (all /sd of the window, sd clamped 1e-6):
 f0 max|resid|, f1 rms resid of best single-sinusoid LS fit on the full window (period grid 4..64, K=160 log steps)
 f2 |mean(first32)-mean(last32)|, f3 max|first diff|, f4 max|second diff|,
 f5 |log(best period half1 / best period half2)|, f6 |amp1-amp2|, f7 max|v-mean|.
Logistic head, positive class upweighted to balance, Adam lr .05, 4000 full-batch steps, L2 1e-3.
Weights file: int32 magic 0x31524646, d, F, 0; then doubles mean[F], invstd[F], w[F], bias."""
import json, math, struct, sys

import numpy as np

D, K = 64, 160


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit_scan(V, omegas):
    """Best (by rms) single-sinusoid LS fit per row. Returns max|resid|, rms, omega, amplitude."""
    n = V.shape[0]
    best_rms = np.full(n, np.inf)
    best_max = np.full(n, np.inf)
    best_om = np.full(n, omegas[0])
    best_amp = np.zeros(n)
    t = np.arange(V.shape[1], dtype=np.float64)
    for om in omegas:
        c, s = np.cos(om * t), np.sin(om * t)
        A = np.stack([np.ones_like(c), c, s], axis=1)          # d x 3
        ATA = A.T @ A
        coef = np.linalg.solve(ATA, (V @ A).T).T               # n x 3
        R = V - coef @ A.T
        rms = np.sqrt((R * R).mean(axis=1))
        mx = np.abs(R).max(axis=1)
        amp = np.sqrt(coef[:, 1] ** 2 + coef[:, 2] ** 2)
        upd = rms < best_rms
        best_rms = np.where(upd, rms, best_rms)
        best_max = np.where(upd, mx, best_max)
        best_om = np.where(upd, om, best_om)
        best_amp = np.where(upd, amp, best_amp)
    return best_max, best_rms, best_om, best_amp


def features(V):
    n = V.shape[0]
    sd = np.maximum(V.std(axis=1), 1e-6)
    periods = 4.0 * 16.0 ** (np.arange(K, dtype=np.float64) / (K - 1))
    omegas = 2.0 * np.pi / periods
    m1, m2 = V[:, :32].mean(1), V[:, 32:].mean(1)
    mx1, rms1, p1, a1 = fit_scan(V[:, :32], omegas)
    mx2, rms2, p2, a2 = fit_scan(V[:, 32:], omegas)
    mxF, rmsF, _, _ = fit_scan(V, omegas)
    d1 = np.abs(np.diff(V, axis=1)).max(1)
    d2 = np.abs(np.diff(V, 2, axis=1)).max(1)
    F = np.stack([
        mxF / sd, rmsF / sd, np.abs(m1 - m2) / sd, d1 / sd, d2 / sd,
        np.abs(np.log(p1 / p2)), np.abs(a1 - a2) / sd,
        np.abs(V - V.mean(1, keepdims=True)).max(1) / sd,
    ], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(V)
    Fd = F.shape[1]
    mu = F.mean(0)
    sg = np.maximum(F.std(0), 1e-9)
    Z = (F - mu) / sg
    npos = y.sum()
    wpos = (len(y) - npos) / max(npos, 1.0)
    sw = np.where(y == 1.0, wpos, 1.0)
    sws = sw.sum()
    w = np.zeros(Fd)
    b = 0.0
    mw = vw = np.zeros(Fd)
    mb = vb = 0.0
    LR, L2, ITERS = 0.05, 1e-3, 4000
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = ((p - y) * sw) / sws
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31524646, D, Fd, 0)
    out += mu.astype("<f8").tobytes()
    out += (1.0 / sg).astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fourier-residual inference: ./infer weights.bin in.rec N
 * Recomputes the 8 spectral/residual features in double and applies the stored
 * z-score + logistic head. Output record: one byte, 1 if score > 0 else 0. */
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

#define D 64
#define K 160

static double ct[K][D], st[K][D], omegas[K];

static void init_grid(void) {
    for (int k = 0; k < K; k++) {
        double p = 4.0 * pow(16.0, (double)k / (double)(K - 1));
        omegas[k] = 2.0 * M_PI / p;
        for (int i = 0; i < D; i++) {
            ct[k][i] = cos(omegas[k] * (double)i);
            st[k][i] = sin(omegas[k] * (double)i);
        }
    }
}

/* best (by rms) single-sinusoid LS fit of v[0..n-1]; matches train.py exactly */
static void fit_scan(const double *v, int n, double *bmax, double *brms, double *bom, double *bamp) {
    *brms = INFINITY; *bmax = INFINITY; *bom = omegas[0]; *bamp = 0.0;
    for (int k = 0; k < K; k++) {
        double s1 = 0, sc = 0, ss = 0, scc = 0, sss = 0, scs = 0, tc = 0, ts = 0;
        for (int i = 0; i < n; i++) {
            double vi = v[i], ci = ct[k][i], si = st[k][i];
            s1 += vi; tc += vi * ci; ts += vi * si;
            sc += ci; ss += si; scc += ci * ci; sss += si * si; scs += ci * si;
        }
        double M00 = n, M01 = sc, M02 = ss, M11 = scc, M12 = scs, M22 = sss;
        double det = M00 * (M11 * M22 - M12 * M12) - M01 * (M01 * M22 - M12 * M02) + M02 * (M01 * M12 - M11 * M02);
        if (det == 0.0) continue;
        double a = (s1 * (M11 * M22 - M12 * M12) - M01 * (tc * M22 - M12 * ts) + M02 * (tc * M12 - M11 * ts)) / det;
        double b = (M00 * (tc * M22 - M12 * ts) - s1 * (M01 * M22 - M12 * M02) + M02 * (M01 * ts - tc * M02)) / det;
        double c = (M00 * (M11 * ts - tc * M12) - M01 * (M01 * ts - tc * M02) + s1 * (M01 * M12 - M11 * M02)) / det;
        double sr = 0, mx = 0;
        for (int i = 0; i < n; i++) {
            double r = v[i] - (a + b * ct[k][i] + c * st[k][i]);
            sr += r * r;
            double ar = fabs(r);
            if (ar > mx) mx = ar;
        }
        double rms = sqrt(sr / n);
        if (rms < *brms) {
            *brms = rms; *bmax = mx; *bom = omegas[k]; *bamp = hypot(b, c);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x46 || wb[1] != 0x46 || wb[2] != 0x52 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F, pad;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (d != D || F != 8 || pad != 0 || nw != 16 + 8L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *isg = mu + F;
    const double *W = isg + F;
    double bias;
    memcpy(&bias, W + F, sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_grid();
    double v[D], feat[8], score_in[F];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0;
        for (int j = 0; j < D; j++) { v[j] = (double)xi[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
        mean /= D;
        double var = 0, mxz = 0;
        for (int j = 0; j < D; j++) {
            double dv = v[j] - mean;
            var += dv * dv;
            double az = fabs(dv);
            if (az > mxz) mxz = az;
        }
        double sd = sqrt(var / D);
        if (sd < 1e-6) sd = 1e-6;
        double m1 = 0, m2 = 0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[32 + j]; }
        m1 /= 32.0; m2 /= 32.0;
        double md1 = 0, md2 = 0;
        for (int j = 0; j + 1 < D; j++) {
            double a = fabs(v[j + 1] - v[j]);
            if (a > md1) md1 = a;
        }
        for (int j = 0; j + 2 < D; j++) {
            double a = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]);
            if (a > md2) md2 = a;
        }
        double bmx1, brms1, bom1, bamp1, bmx2, brms2, bom2, bamp2, bmxF, brmsF, bomF, bampF;
        fit_scan(v, 32, &bmx1, &brms1, &bom1, &bamp1);
        fit_scan(v + 32, 32, &bmx2, &brms2, &bom2, &bamp2);
        fit_scan(v, D, &bmxF, &brmsF, &bomF, &bampF);
        feat[0] = bmxF / sd;
        feat[1] = brmsF / sd;
        feat[2] = fabs(m1 - m2) / sd;
        feat[3] = md1 / sd;
        feat[4] = md2 / sd;
        feat[5] = fabs(log(bom1 / bom2));
        feat[6] = fabs(bamp1 - bamp2) / sd;
        feat[7] = mxz / sd;
        double s = bias;
        for (int f = 0; f < F; f++) s += W[f] * ((feat[f] - mu[f]) * isg[f]);
        (void)score_in;
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```