```hypothesis
Family "resid-spec": a hand-crafted feature extractor + small MLP, exported as one weights blob.
Anomaly windows here have specific structure: a spike breaks a 5-point moving-average smooth;
a level shift shows up in half/quarter means; a frequency change decorrelates the two 32-sample
halves' periodograms. 48 features (residual stats, quarter-mean deltas, per-half log periodograms
k=1..12, dominant-bin shift, spectral dominance, autocorrelation, first-difference stats) feed a
16-unit ReLU layer trained with class-weighted softmax (10% positives). This should beat
label-linear, which must learn the equivalent detectors from 64 raw byte lookups with only 4000
samples. Failure mode: if the injected anomalies are not captured by these features (e.g. subtle
chirps), dev accuracy will be at or below label-linear's, and the family should be dropped.
```

```python
"""resid-spec family: handcrafted residual/spectral features + small ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features (48, all computed from the 64 decoded samples x = byte*8/255 - 4):
  mean, sd, range; moving-5 residuals (max abs, min, mean abs, sd, maxabs/sd, count>2sd);
  quarter means (q1-q0, q3-q2, max adjacent diff);
  per-half periodograms k=1..12 (log1p power, 12+12), log energy ratio, dominant-bin shift,
  dominant bins, spectral dominance of each half; autocorr lag1/lag2; first-difference max/mean/sd.
Each feature is z-scored with training stats; MLP H=16 ReLU, class-weighted softmax, Adam
lr 3e-3, L2 1e-4, minibatch 64, 250 epochs. Weights file: int32 magic 0x52455331, F, H, C;
float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 7, 16, 3e-3, 1e-4, 64, 250
MAGIC = 0x52455331

COS = np.cos(2.0 * np.pi * np.outer(np.arange(32), np.arange(1, 13)) / 32.0)
SIN = np.sin(2.0 * np.pi * np.outer(np.arange(32), np.arange(1, 13)) / 32.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    m = X.mean(1)
    sd = X.std(1)
    Xp = np.concatenate([X[:, :2], X, X[:, -2:]], axis=1)
    S = (Xp[:, :-4] + Xp[:, 1:-3] + Xp[:, 2:-2] + Xp[:, 3:-1] + Xp[:, 4:]) / 5.0
    R = X - S
    aR = np.abs(R)
    sdR = R.std(1)
    q = X.reshape(n, 4, 16).mean(2)
    X1, X2 = X[:, :32], X[:, 32:]
    p1 = (X1 @ COS) ** 2 + (X1 @ SIN) ** 2
    p2 = (X2 @ COS) ** 2 + (X2 @ SIN) ** 2
    t1, t2 = p1.sum(1), p2.sum(1)
    am1 = p1.argmax(1) + 1.0
    am2 = p2.argmax(1) + 1.0
    r = X - m[:, None]
    ac1 = (r[:, :-1] * r[:, 1:]).mean(1) / np.maximum(sd * sd, 1e-12)
    ac2 = (r[:, :-2] * r[:, 2:]).mean(1) / np.maximum(sd * sd, 1e-12)
    d = np.abs(X[:, 1:] - X[:, :-1])
    cols = [
        m, sd, X.max(1) - X.min(1),
        aR.max(1), R.min(1), aR.mean(1), sdR,
        aR.max(1) / np.maximum(sdR, 1e-12),
        (aR > 2 * sdR[:, None]).sum(1) / 64.0,
        q[:, 1] - q[:, 0], q[:, 3] - q[:, 2], np.abs(np.diff(q, axis=1)).max(1),
        np.log1p(p1), np.log1p(p2),
        np.log(np.maximum(t2, 1e-12) / np.maximum(t1, 1e-12)),
        am2 - am1, am1, am2,
        p1.max(1) / np.maximum(t1, 1e-12), p2.max(1) / np.maximum(t2, 1e-12),
        ac1, ac2, d.max(1), d.mean(1), d.std(1),
    ]
    return np.concatenate([c if c.ndim == 2 else c[:, None] for c in cols], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = feats(X)
    F = Fv.shape[1]
    mu = Fv.mean(0)
    sg_ = Fv.std(0)
    sg_[sg_ == 0] = 1.0
    Z = ((Fv - mu) / sg_).astype(np.float32)
    n = len(Z)
    npos = max(int((y == 1).sum()), 1)
    nneg = max(int((y == 0).sum()), 1)
    sw = np.where(y == 1, 0.5 / npos, 0.5 / nneg).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * ww[:, None]).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sg_.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* resid-spec family: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes 48 handcrafted features (see train.py), z-scores them with
 * stored stats, runs a small ReLU MLP, writes one class byte per record.
 * Weights: int32 magic 0x52455331, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x52455331
#define D 64
#define HALF 32
#define NB 12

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

static double CT[NB][HALF], ST[NB][HALF];

static void init_tables(void) {
    for (int kk = 0; kk < NB; kk++)
        for (int i = 0; i < HALF; i++) {
            double a = 2.0 * M_PI * (kk + 1) * i / (double)HALF;
            CT[kk][i] = cos(a); ST[kk][i] = sin(a);
        }
}

static void feats(const unsigned char *b, float *out) {
    double x[D], R[D], q[4], p[2][NB], tot[2] = {0, 0};
    int am[2] = {0, 0};
    double dom[2];
    for (int i = 0; i < D; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    double m = 0; for (int i = 0; i < D; i++) m += x[i]; m /= D;
    double v = 0; for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m);
    double sd = sqrt(v / D);
    for (int i = 0; i < D; i++) {
        double s = 0;
        for (int j = -2; j <= 2; j++) {
            int k = i + j; if (k < 0) k = 0; if (k > D - 1) k = D - 1;
            s += x[k];
        }
        R[i] = x[i] - s / 5.0;
    }
    double sdR = 0; for (int i = 0; i < D; i++) sdR += R[i] * R[i]; sdR = sqrt(sdR / D);
    double maxabs = 0, minres = 0, meanabs = 0; int cnt = 0;
    for (int i = 0; i < D; i++) {
        double a = fabs(R[i]);
        if (a > maxabs) maxabs = a;
        if (R[i] < minres) minres = R[i];
        meanabs += a;
        if (a > 2 * sdR) cnt++;
    }
    meanabs /= D;
    for (int k = 0; k < 4; k++) {
        double s = 0;
        for (int i = 0; i < 16; i++) s += x[16 * k + i];
        q[k] = s / 16.0;
    }
    double maxadj = 0;
    for (int k = 0; k < 3; k++) { double dd = fabs(q[k + 1] - q[k]); if (dd > maxadj) maxadj = dd; }
    for (int hf = 0; hf < 2; hf++) {
        int base = hf * HALF;
        for (int kk = 0; kk < NB; kk++) {
            double re = 0, im = 0;
            for (int i = 0; i < HALF; i++) { re += x[base + i] * CT[kk][i]; im += x[base + i] * ST[kk][i]; }
            p[hf][kk] = re * re + im * im;
            tot[hf] += p[hf][kk];
            if (p[hf][kk] > p[hf][am[hf]]) am[hf] = kk;
        }
        dom[hf] = p[hf][am[hf]] / (tot[hf] > 0 ? tot[hf] : 1e-12);
    }
    double ac1 = 0, ac2 = 0, den = sd * sd > 1e-12 ? sd * sd : 1e-12;
    for (int i = 0; i < D - 1; i++) ac1 += (x[i] - m) * (x[i + 1] - m);
    ac1 /= D * den;
    for (int i = 0; i < D - 2; i++) ac2 += (x[i] - m) * (x[i + 2] - m);
    ac2 /= D * den;
    double dmax = 0, dsum = 0, dv = 0;
    double db[D - 1];
    for (int i = 0; i < D - 1; i++) { db[i] = fabs(x[i + 1] - x[i]); dsum += db[i]; if (db[i] > dmax) dmax = db[i]; }
    dsum /= D - 1;
    for (int i = 0; i < D - 1; i++) dv += (db[i] - dsum) * (db[i] - dsum);
    double dsd = sqrt(dv / (D - 1));
    double f[64]; int o = 0;
    f[o++] = m; f[o++] = sd; f[o++] = x[0] == x[0] ? 0.0 : 0.0; /* placeholder replaced below */
    /* recompute range properly */
    double mn = x[0], mx = x[0];
    for (int i = 1; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    f[2] = mx - mn;
    f[o >= 3 ? 3 : 3] = maxabs; o = 4;
    f[o++] = minres; f[o++] = meanabs; f[o++] = sdR;
    f[o++] = maxabs / (sdR > 1e-12 ? sdR : 1e-12);
    f[o++] = (double)cnt / D;
    f[o++] = q[1] - q[0]; f[o++] = q[3] - q[2]; f[o++] = maxadj;
    for (int kk = 0; kk < NB; kk++) f[o++] = log1p(p[0][kk]);
    for (int kk = 0; kk < NB; kk++) f[o++] = log1p(p[1][kk]);
    f[o++] = log((tot[1] > 1e-12 ? tot[1] : 1e-12) / (tot[0] > 1e-12 ? tot[0] : 1e-12));
    f[o++] = (double)(am[1] - am[0]); f[o++] = (double)am[0]; f[o++] = (double)am[1];
    f[o++] = dom[0]; f[o++] = dom[1];
    f[o++] = ac1; f[o++] = ac2;
    f[o++] = dmax; f[o++] = dsum; f[o++] = dsd;
    for (int i = 0; i < o && i < 64; i++) out[i] = (float)f[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    long F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 4096 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (F + F + F * H + H + H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sg = mu + F;
    const float *W1 = sg + F, *b1 = W1 + F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * 64);
    float *z = malloc(sizeof(float) * F), *h = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, (float *)fv);
        for (long j = 0; j < F; j++) z[j] = (float)(((double *)fv)[j] - mu[j]) / (sg[j] != 0.0f ? sg[j] : 1.0f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            const float *w = W1 + u;
            for (long j = 0; j < F; j++) a += (double)z[j] * w[(long)j * H];
            h[u] = a > 0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < H; u++) a += (double)h[u] * W2[(long)u * C + c];
            s[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```