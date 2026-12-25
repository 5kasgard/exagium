```hypothesis
Family: label-ares — "anomaly residual statistics": a hand-crafted feature extractor plus a small logistic head.
Decode bytes to volts, z-score each of the 64 positions against training stats, then reduce the window to ~10
interpretable statistics (mean/max |z|, energy, first/second-difference magnitudes, block mean shift, exceedance
count, lag-1 autocorrelation). Anomalies here are local events (spike, level shift, frequency change) on top of a
smooth shared sinusoid prior, so per-position residuals and differencing operators should separate them far better
than a global linear model on raw byte tables, while costing only O(64) float ops per item (cheaper than the 64x2
table lookup + argmax of label-linear at inference? similar cost, but training is tiny and stable). If dev accuracy
does not beat label-linear (≈ majority floor 0.895 + margin), or if the frequency-change class dominates errors and
no feature helps, the family fails and should be dropped.
```

```python
"""label-ares: anomaly residual statistics + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights format: int32 magic 0x41455331, D(=64), F, C; float32 mu[D], sd[D], fmu[F], fsd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-3, 64, 400000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V, mu, sd):
    """V: (n, D) float64 volts; mu, sd: (D,) position stats."""
    n, D = V.shape
    Z = (V - mu) / sd
    dv = np.diff(V, axis=1)                      # (n, D-1)
    d2 = np.diff(V, 2, axis=1)                   # (n, D-2)
    blocks = V.reshape(n, 4, D // 4).mean(axis=2)
    bd = np.abs(blocks[:, :, None] - blocks[:, None, :]).reshape(n, -1).max(axis=1)
    vc = V - V.mean(axis=1, keepdims=True)
    ac = (vc[:, :-1] * vc[:, 1:]).sum(1) / np.maximum((vc * vc).sum(1), 1e-9)
    F = np.stack([
        np.abs(Z).mean(1),
        np.abs(Z).max(1),
        (Z * Z).mean(1),
        np.abs(dv).max(1),
        np.abs(dv).mean(1),
        np.abs(d2).max(1),
        np.abs(d2).mean(1),
        bd,
        (np.abs(Z) > 3.0).mean(1),
        ac,
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    D = X.shape[1]
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mu = V.mean(0)
    sd = V.std(0)
    sd[sd < 1e-6] = 1.0
    Ftr = features(V, mu, sd)
    fmu, fsd = Ftr.mean(0), Ftr.std(0)
    fsd[fsd < 1e-9] = 1.0
    Z = ((Ftr - fmu) / fsd).astype(np.float32)
    n, F = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W + b)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41455331, D, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ares: ./infer weights.bin in.rec N
 * Weight format: int32 magic 0x41455331, D, F, C; float32 mu[D], sd[D], fmu[F], fsd[F], W[F][C], b[C].
 * Output record is one byte: argmax class (first max wins). */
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

static float rf(const unsigned char *p) {
    union { uint32_t u; float f; } c;
    c.u = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
    return c.f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(w, "\x31\x53\x45\x41", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t D, F, C;
    memcpy(&D, w + 4, 4); memcpy(&F, w + 8, 4); memcpy(&C, w + 12, 4);
    if (D < 1 || F < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 16L + 4L * (2L * D + 2L * F + (long)F * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *mu = w + 16, *sd = mu + 4 * D, *fmu = sd + 4 * D, *fsd = fmu + 4 * F;
    const unsigned char *Wp = fsd + 4 * F, *bp = Wp + 4L * F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *V = malloc(sizeof(double) * D);
    double *f = malloc(sizeof(double) * F);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) V[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        /* z-scored residuals and differencing stats */
        double az = 0, zz = 0, mz = 0, adv = 0, mdv = 0, ad2 = 0, md2 = 0, cnt = 0;
        double dmax = 0, d2max = 0;
        double vm = 0;
        for (int j = 0; j < D; j++) vm += V[j];
        vm /= D;
        for (int j = 0; j < D; j++) {
            double z = (V[j] - rf(mu + 4L * j)) / rf(sd + 4L * j);
            double a = z > 0 ? z : -z;
            az += a; zz += z * z; if (a > mz) mz = a;
            if (a > 3.0) cnt += 1.0;
        }
        az /= D; zz /= D; cnt /= D;
        for (int j = 0; j + 1 < D; j++) {
            double d = V[j + 1] - V[j], a = d > 0 ? d : -d;
            adv += a; if (a > mdv) mdv = a;
        }
        adv /= D - 1;
        for (int j = 0; j + 2 < D; j++) {
            double d = V[j + 2] - 2.0 * V[j + 1] + V[j], a = d > 0 ? d : -d;
            ad2 += a; if (a > md2) md2 = a;
        }
        ad2 /= D - 2;
        double bd = 0;
        for (int a = 0; a < 4; a++) {
            double ma = 0;
            for (int j = a * D / 4; j < (a + 1) * D / 4; j++) ma += V[j];
            ma /= D / 4;
            for (int b2 = a + 1; b2 < 4; b2++) {
                double mb = 0;
                for (int j = b2 * D / 4; j < (b2 + 1) * D / 4; j++) mb += V[j];
                mb /= D / 4;
                double d = ma - mb; if (d < 0) d = -d;
                if (d > bd) bd = d;
            }
        }
        double num = 0, den = 0;
        for (int j = 0; j < D; j++) { double c = V[j] - vm; num += c * c; }
        for (int j = 0; j + 1 < D; j++) num += 0; /* keep structure simple */
        double n1 = 0, d1 = 0, d2v = 0;
        for (int j = 0; j < D; j++) {
            double c = V[j] - vm;
            if (j + 1 < D) n1 += c * (V[j + 1] - vm);
            d1 += c * c; d2v += c * c;
        }
        (void)num; (void)den; (void)d2v;
        double ac = n1 / (d1 > 1e-9 ? d1 : 1e-9);
        f[0] = az; f[1] = mz; f[2] = zz; f[3] = mdv; f[4] = adv;
        f[5] = md2; f[6] = ad2; f[7] = bd; f[8] = cnt; f[9] = ac;
        for (int c2 = 0; c2 < C; c2++) sc[c2] = rf(bp + 4L * c2);
        for (int j = 0; j < F; j++) {
            double z = (f[j] - rf(fmu + 4L * j)) / rf(fsd + 4L * j);
            for (int c2 = 0; c2 < C; c2++) sc[c2] += z * rf(Wp + 4L * ((long)j * C + c2));
        }
        unsigned char best = 0;
        for (int c2 = 1; c2 < C; c2++) if (sc[c2] > sc[best]) best = (unsigned char)c2;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```