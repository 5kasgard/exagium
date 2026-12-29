```hypothesis
Family "feat-mlp2": a small hand-crafted feature extractor (18 scalars capturing spike, level shift and
frequency change signatures: split means/stds, max/mean |first difference|, second differences, high-frequency
energy overall and per half, lag-1 autocorrelation, zero crossings, deviation from local mean, threshold counts)
followed by a one-hidden-layer ReLU MLP (12 units) trained with Adam on standardized features.
Anomalies here are exactly local-spike / level-shift / spectral signatures, so 18 engineered scalars should
capture nearly all signal at a fraction of the cost of any window model: inference is a few hundred float ops
per item. The weights file stores the feature mean/sd so C re-derives features identically.
Failure mode: if the true anomaly statistics are not separable by these scalars, dev accuracy will sit near the
linear table family (~0.93-0.96) instead of beating it; the cost saving would then be the only gain.
```

```python
"""feat-mlp2: 18 hand-crafted anomaly features + 12-unit ReLU MLP, Adam.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
weights.bin: int32 magic 0x41464C31, D, H, C; float32 mu[D], sd[D],
             W1[D*W] (W=H, or C if H==0), b1[W], and if H: W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

D_FEAT = 18
H, SEED, LR, L2, BATCH, EPOCHS = 12, 1, 3e-3, 1e-4, 64, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X float64 (n,64) -> (n,18). Must mirror feats_c in infer.c exactly (double math)."""
    n, d = X.shape
    F = np.empty((n, D_FEAT))
    F[:, 0] = X.mean(1)
    F[:, 1] = X.std(1)
    F[:, 2] = X.min(1)
    F[:, 3] = X.max(1)
    F[:, 4] = X.max(1) - X.min(1)
    F[:, 5] = X[:, :d // 2].mean(1) - X[:, d // 2:].mean(1)
    dif = np.diff(X, axis=1)                      # (n, d-1)
    F[:, 6] = np.abs(dif).max(1)
    F[:, 7] = np.abs(dif).mean(1)
    d2 = np.diff(dif, axis=1)                     # (n, d-2)
    F[:, 8] = np.abs(d2).max(1)
    F[:, 9] = (dif * dif).sum(1) / (d - 1)
    m = F[:, 0:1]
    xc = X - m
    num = (xc[:, :-1] * xc[:, 1:]).sum(1)
    den = (xc * xc).sum(1)
    F[:, 10] = num / np.where(den > 0, den, 1.0)
    sgn = np.sign(dif)
    F[:, 11] = (sgn[:, 1:] * sgn[:, :-1] < 0).sum(1)
    F[:, 12] = X[:, :d // 2].std(1)
    F[:, 13] = X[:, d // 2:].std(1)
    dif1, dif2 = dif[:, :d // 2 - 1], dif[:, d // 2:]
    F[:, 14] = (dif1 * dif1).sum(1) / (d // 2 - 1)
    F[:, 15] = (dif2 * dif2).sum(1) / (d - d // 2 - 1)
    # max |x[i] - mean of neighbours within +/-3 (excluding i)|
    best = np.zeros(n)
    for i in range(d):
        lo, hi = max(0, i - 3), min(d, i + 4)
        s, c = 0.0, 0
        for j in range(lo, hi):
            if j != i:
                s += X[:, j]; c += 1
        best = np.maximum(best, np.abs(X[:, i] - s / c))
    F[:, 16] = best
    F[:, 17] = (np.abs(dif) > 20.0).sum(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X.astype(np.float64))
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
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
    out = struct.pack("<4i", 0x41464C31, D_FEAT, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp2: 18 anomaly features + 12-unit ReLU MLP.  ./infer weights.bin in.rec N
 * weights.bin: int32 magic 0x41464C31, D, H, C; f32 mu[D], sd[D], W1[D*W], b1[W], [W2[H*C], b2[C]]. */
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

#define D 18
#define DM 64

static void feats_c(const unsigned char *xb, double *F) {
    double x[DM];
    for (int i = 0; i < DM; i++) x[i] = (double)xb[i];
    double sum = 0, sum2 = 0, mn = x[0], mx = x[0];
    for (int i = 0; i < DM; i++) { sum += x[i]; sum2 += x[i] * x[i]; if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double mean = sum / DM;
    F[0] = mean;
    F[1] = sum2 / DM - mean * mean; if (F[1] < 0) F[1] = 0; F[1] = sqrt(F[1]);
    F[2] = mn; F[3] = mx; F[4] = mx - mn;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < DM / 2; i++) s1 += x[i];
    for (int i = DM / 2; i < DM; i++) s2 += x[i];
    F[5] = s1 / (DM / 2) - s2 / (DM - DM / 2);
    double mabs = 0, amean = 0, hf = 0, cnt20 = 0;
    for (int i = 0; i < DM - 1; i++) {
        double dv = x[i + 1] - x[i], a = dv < 0 ? -dv : dv;
        if (a > mabs) mabs = a;
        amean += a; hf += dv * dv;
        if (a > 20.0) cnt20 += 1.0;
    }
    F[6] = mabs; F[7] = amean / (DM - 1); F[9] = hf / (DM - 1); F[17] = cnt20;
    double m2 = 0, d2max = 0;
    for (int i = 0; i < DM - 2; i++) {
        double dv = x[i + 2] - 2 * x[i + 1] + x[i], a = dv < 0 ? -dv : dv;
        m2 += a * a;
        if (a > d2max) d2max = a;
    }
    m2 /= (DM - 2);
    F[8] = d2max; (void)m2;
    double num = 0, den = 0;
    for (int i = 0; i < DM; i++) { double a = x[i] - mean; if (i < DM - 1) num += a * (x[i + 1] - mean); den += a * a; }
    F[10] = den > 0 ? num / den : 0.0;
    double zc = 0;
    for (int i = 0; i < DM - 2; i++)
        if (((x[i + 1] - x[i]) * (x[i + 2] - x[i + 1])) < 0) zc += 1.0;
    F[11] = zc;
    double v1 = 0, v2 = 0;
    for (int i = 0; i < DM / 2; i++) { double a = x[i] - s1 / (DM / 2); v1 += a * a; }
    for (int i = DM / 2; i < DM; i++) { double a = x[i] - s2 / (DM - DM / 2); v2 += a * a; }
    F[12] = sqrt(v1 / (DM / 2));
    F[13] = sqrt(v2 / (DM - DM / 2));
    double h1 = 0, h2 = 0;
    for (int i = 0; i < DM / 2 - 1; i++) { double dv = x[i + 1] - x[i]; h1 += dv * dv; }
    for (int i = DM / 2; i < DM - 1; i++) { double dv = x[i + 1] - x[i]; h2 += dv * dv; }
    F[14] = h1 / (DM / 2 - 1);
    F[15] = h2 / (DM - DM / 2 - 1);
    double best = 0;
    for (int i = 0; i < DM; i++) {
        double s = 0; int c = 0;
        for (int j = i - 3; j <= i + 3; j++) {
            if (j < 0 || j >= DM || j == i) continue;
            s += x[j]; c++;
        }
        double dv = x[i] - s / c; if (dv < 0) dv = -dv;
        if (dv > best) best = dv;
    }
    F[16] = best;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (d != D || C < 1 || C > 256 || H < 0 || H > 4096 ||
        nw != 16 + 4L * (2L * d + (long)d * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + d;
    const float *W1 = sd + d, *b1 = W1 + (long)d * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[D], z[D];
    float *acc = malloc(sizeof(float) * (W > C ? W : C));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != DM) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, DM); return 3; }
        feats_c(xi, F);
        for (int j = 0; j < D; j++) {
            double s = (double)sd[j]; if (s < 1e-12f) s = 1e-12f;
            z[j] = (F[j] - (double)mu[j]) / s;
        }
        const float *sc;
        if (H) {
            for (int u = 0; u < H; u++) {
                double a = (double)b1[u];
                const float *w = W1 + (long)u;
                for (int j = 0; j < D; j++) a += z[j] * (double)w[(long)j * H];
                acc[u] = a > 0.0 ? (float)a : 0.0f;
            }
            float s0[C > 0 ? 256 : 1]; float *sv = C <= 256 ? s0 : malloc(sizeof(float) * C);
            for (int c = 0; c < C; c++) {
                double a = (double)b2[c];
                for (int u = 0; u < H; u++) a += (double)acc[u] * (double)W2[(long)u * C + c];
                sv[c] = (float)a;
            }
            unsigned char best = 0;
            for (int c = 1; c < C; c++) if (sv[c] > sv[best]) best = (unsigned char)c;
            put_rec(stdout, &best, 1);
            if (C > 256) free(sv);
            continue;
        }
        for (int c = 0; c < C; c++) {
            double a = (double)b1[c];
            const float *w = W1 + (long)c;
            for (int j = 0; j < D; j++) a += z[j] * (double)w[(long)j * C];
            acc[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```