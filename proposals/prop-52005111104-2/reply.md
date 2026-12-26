```hypothesis
Family: label-spectral — engineered robust-residual features + small MLP head.
Each 64-sample window is decoded to floats; we compute (a) deviation from a
truncated median filter (catches spikes), (b) residual after reconstructing the
window from its dominant DFT bin (k>=1) plus DC (catches level shifts and
frequency changes, since a frequency change leaves large structured residual),
and (c) spectral-shape stats (top-4 normalized magnitudes, residual/total
energy, half-window residual mean gap). A 12-feature standardized 12->16->2
ReLU MLP is trained with Adam. Anomalies are, by construction, outliers in
these residual/spectral statistics, so this should beat label-linear, which
must learn the same structure from raw bytes. If dev accuracy is <=
label-linear's (majority floor ~0.895), the engineered features do not capture
the injected anomaly types and the family fails.
```
```python
"""label-spectral: robust-residual + spectral features, small MLP head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Weights: int32 magic 0x53504543, F, H, C; float32 mean[F], inv_sd[F],
W1[F*W], b1[W]; if H: float32 W2[H*C], b2[C] (W = H or C)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
SPLITS = (16, 32, 48)
TWO_PI = 2.0 * math.pi


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def medfilt_row(v):
    n = len(v)
    out = np.empty(n)
    for j in range(n):
        w = np.sort(v[max(0, j - 3):j + 4])
        out[j] = w[len(w) // 2]
    return out


def dft_mags(v):
    n = len(v)
    j = np.arange(n)
    re = np.empty(33); im = np.empty(33); m = np.empty(33)
    for k in range(0, 33):
        ang = TWO_PI * k * j / n
        re[k] = np.sum(v * np.cos(ang))
        im[k] = -np.sum(v * np.sin(ang))
        m[k] = math.hypot(re[k], im[k])
    return re, im, m


def features(X):
    n = X.shape[0]
    F = 12
    out = np.empty((n, F))
    for i in range(n):
        v = X[i].astype(np.float64) * (8.0 / 255.0) - 4.0
        med = medfilt_row(v)
        re, im, m = dft_mags(v)
        order = np.argsort(-m[1:33], kind="stable") + 1
        sel = order[:4]
        recon = np.sum(v) / 64.0
        ang = TWO_PI * np.outer(np.arange(64), sel) / 64.0
        recon = recon + (2.0 / 64.0) * np.sum(
            re[sel] * np.cos(ang) - im[sel] * np.sin(ang), axis=1)
        r = v - recon
        vm = v - v.mean()
        den = float(np.sum(vm * vm)) + 1e-12
        se = float(np.sum(m[1:33] ** 2))
        rm = float(np.sum(r * r))
        f = np.empty(F)
        f[0] = np.max(np.abs(v - med))
        f[1] = np.max(np.abs(np.diff(v))) if len(v) > 1 else 0.0
        f[2] = r.mean()
        f[3] = r.std()
        f[4] = np.max(np.abs(r))
        f[5] = rm / den
        f[6] = se / den
        f[7:11] = m[sel] / (math.sqrt(se) + 1e-12)
        f[11] = max(abs(r[:s].mean() - r[s:].mean()) for s in SPLITS)
        out[i] = f
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    A = features(X)
    mu = A.mean(axis=0)
    sd = A.std(axis=0); sd[sd < 1e-8] = 1.0
    isd = 1.0 / sd
    Z = ((A - mu) * isd).astype(np.float32)
    n, F = Z.shape
    W = H
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            Sc = h @ W2 + b2
            Sc = Sc - Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53504543, F, H, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spectral: ./infer weights.bin in.rec N
 * Features (must match train.py): truncated median filter, 64-point DFT
 * (k=0..32), top-4 (k>=1) reconstruction residual, spectral stats; then
 * standardized 12->H(relu)->C MLP. Output: one byte, argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 12
static const int SPLITS[3] = {16, 32, 48};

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

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void compute_features(const unsigned char *xb, double *f) {
    double v[64], med[64], re[33], im[33], mg[33];
    for (int j = 0; j < 64; j++) v[j] = xb[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < 64; j++) {
        int lo = j - 3 < 0 ? 0 : j - 3, hi = j + 4 > 64 ? 64 : j + 4;
        double w[7]; int m = 0;
        for (int q = lo; q < hi; q++) w[m++] = v[q];
        qsort(w, m, sizeof(double), cmp_double);
        med[j] = w[m / 2];
    }
    double vmean = 0.0;
    for (int j = 0; j < 64; j++) vmean += v[j];
    vmean /= 64.0;
    double den = 0.0;
    for (int j = 0; j < 64; j++) { double d = v[j] - vmean; den += d * d; }
    den += 1e-12;
    for (int k = 0; k <= 32; k++) {
        double sr = 0.0, si = 0.0;
        for (int j = 0; j < 64; j++) {
            double ang = 2.0 * M_PI * (double)k * (double)j / 64.0;
            sr += v[j] * cos(ang);
            si -= v[j] * sin(ang);
        }
        re[k] = sr; im[k] = si; mg[k] = hypot(sr, si);
    }
    int sel[4];
    for (int t = 0; t < 4; t++) {
        int best = -1;
        for (int k = 1; k <= 32; k++) {
            int taken = 0;
            for (int q = 0; q < t; q++) if (sel[q] == k) taken = 1;
            if (taken) continue;
            if (best < 0 || mg[k] > mg[best]) best = k; /* ties: smaller k kept */
        }
        sel[t] = best;
    }
    double recon[64];
    for (int j = 0; j < 64; j++) recon[j] = 0.0;
    for (int j = 0; j < 64; j++) recon[j] = vmean;
    for (int t = 0; t < 4; t++) {
        int k = sel[t];
        for (int j = 0; j < 64; j++) {
            double ang = 2.0 * M_PI * (double)k * (double)j / 64.0;
            recon[j] += (2.0 / 64.0) * (re[k] * cos(ang) - im[k] * sin(ang));
        }
    }
    double r[64], se = 0.0, rm = 0.0, rmean = 0.0;
    for (int k = 1; k <= 32; k++) se += mg[k] * mg[k];
    for (int j = 0; j < 64; j++) { r[j] = v[j] - recon[j]; rmean += r[j]; }
    rmean /= 64.0;
    double rs = 0.0, mxr = 0.0;
    for (int j = 0; j < 64; j++) {
        double d = r[j] - rmean; rs += d * d;
        double a = fabs(r[j]); if (a > mxr) mxr = a;
    }
    double m0 = 0.0;
    for (int j = 0; j < 64; j++) { double a = fabs(v[j] - med[j]); if (a > m0) m0 = a; }
    double m1 = 0.0;
    for (int j = 1; j < 64; j++) { double a = fabs(v[j] - v[j - 1]); if (a > m1) m1 = a; }
    double gap = 0.0;
    for (int s = 0; s < 3; s++) {
        int sp = SPLITS[s], n1 = 0, n2 = 0;
        double a1 = 0.0, a2 = 0.0;
        for (int j = 0; j < 64; j++) {
            if (j < sp) { a1 += r[j]; n1++; } else { a2 += r[j]; n2++; }
        }
        a1 /= n1; a2 /= n2;
        double g = fabs(a1 - a2); if (g > gap) gap = g;
    }
    f[0] = m0; f[1] = m1; f[2] = rmean; f[3] = sqrt(rs / 64.0); f[4] = mxr;
    f[5] = rm ? 0.0 : 0.0; /* placeholder, set below */
    double rm2 = 0.0;
    for (int j = 0; j < 64; j++) rm2 += r[j] * r[j];
    f[5] = rm2 / den;
    f[6] = se / den;
    for (int t = 0; t < 4; t++) f[7 + t] = mg[sel[t]] / (sqrt(se) + 1e-12);
    f[11] = gap;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wf = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, Fi, Hi, Ci;
    memcpy(&magic, wf, 4); memcpy(&Fi, wf + 1, 4); memcpy(&Hi, wf + 2, 4); memcpy(&Ci, wf + 3, 4);
    if (magic != 0x53504543 || Fi != F || Hi < 0 || Ci < 1 || Ci > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    int Hh = Hi, C = Ci, W = Hh ? Hh : C;
    long need = 16 + 4L * ((long)F + F + (long)F * W + W + (Hh ? (long)Hh * C + C : 0));
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = wf + 4, *isd = mean + F, *W1 = isd + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], h[ /*Hh*/ 1024], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, f);
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += (f[j] - (double)mean[j]) * (double)isd[j] * (double)W1[(long)j * Hh + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < Hh; u++) a += h[u] * (double)W2[(long)u * C + c];
            s[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```