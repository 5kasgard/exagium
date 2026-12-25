```hypothesis
Family: label-sigfeat — a small signal-processing feature extractor + multinomial logistic head for
fixed-length byte windows. The three injected anomaly types each leave a distinct scalar fingerprint on a
64-sample sinusoid: spikes show up as a large 3-point residual and max first-difference; level shifts as a
first-half/second-half mean difference; frequency changes as a drop in the fraction of variance captured by
the top DFT bin and a shift of the argmax bin. A linear model on these ~11 physically-motivated features
should separate the classes far better than a linear model on raw byte tables (label-linear), because the
relevant statistics are computed exactly rather than approximated by learned per-byte tables. Cost per item
stays low: features use a stored 8x64 sin/cos table (no libm trig at infer time), then 11x2 dot products.
Failure signature: if dev accuracy of label-sigfeat is at or below label-linear's (i.e. the features do not
add separability beyond what raw-byte tables learn), the family does not work and should be dropped.
```

```python
"""label-sigfeat: handcrafted sinusoid-anomaly features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (on v = byte*8/255 - 4): mean, std, half-mean difference (level shift), max 3-point residual
(spike), max |first difference|, sign-change rate, top/second DFT power fraction (k=1..8), argmax bin,
residual-energy fraction, kurtosis. Weights: int32 magic 0x53463031, d, F, C, K; float32 mu[F], sd[F],
W[F][C], b[C], SIN[K][d], COS[K][d]."""
import json, math, struct, sys

import numpy as np

SEED, EPOCHS, LR, W_POS = 1, 500, 0.05, 2.0  # W_POS tuned on the tuning split (last 20% of train)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, SIN, COS):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    mean = v.mean(axis=1)
    c = v - mean[:, None]
    std = np.sqrt((c * c).mean(axis=1))
    half = v[:, :d // 2].mean(axis=1) - v[:, d // 2:].mean(axis=1)
    resid = v[:, 1:-1] - (v[:, :-2] + v[:, 2:]) / 2.0
    f_resid = np.abs(resid).max(axis=1)
    diff = np.abs(np.diff(v, axis=1)).max(axis=1)
    sc = (np.signbit(c[:, 1:]) != np.signbit(c[:, :-1])).sum(axis=1) / (d - 1.0)
    p = (v @ SIN.T) ** 2 + (v @ COS.T) ** 2  # (n, K)
    tot = p.sum(axis=1)
    ps = np.sort(p, axis=1)[:, ::-1]
    p1 = ps[:, 0] / tot
    p2 = ps[:, 1] / tot
    kmax = p.argmax(axis=1).astype(np.float64)
    rest = np.sqrt(np.maximum(0.0, 1.0 - p1 - p2))
    var = np.maximum(std * std, 1e-12)
    kurt = ((c ** 4).mean(axis=1) / (var * var)) - 3.0
    return np.stack([mean, std, half, f_resid, diff, sc, p1, p2, kmax, rest, kurt], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C, K = card["classes"], 8
    i = np.arange(d)
    SIN = np.stack([np.sin(2.0 * math.pi * k * i / d) for k in range(1, K + 1)])
    COS = np.stack([np.cos(2.0 * math.pi * k * i / d) for k in range(1, K + 1)])
    Fv = features(X, SIN, COS)
    mu = Fv.mean(axis=0)
    sd = Fv.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float64)
    Z = np.concatenate([Z, np.ones((n, 1))], axis=1)  # bias row
    w = np.where(y == 1, W_POS, 1.0)
    rng = np.random.default_rng(SEED)
    TH = np.zeros((Fv.shape[1] + 1, C))
    m = np.zeros_like(TH); vs = np.zeros_like(TH); t = 0
    Y = np.eye(C)[y]
    for _ in range(EPOCHS):
        S = Z @ TH
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = ((P - Y) * w[:, None]).T @ Z / w.sum()  # (C, F+1)
        t += 1
        m = 0.9 * m + 0.1 * G.T
        vs = 0.999 * vs + 0.001 * (G.T ** 2)
        TH -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vs / (1 - 0.999 ** t)) + 1e-8)
    Wm, b = TH[:-1], TH[-1]
    out = struct.pack("<5i", 0x53463031, d, Fv.shape[1], C, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wm.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += SIN.astype("<f4").tobytes() + COS.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Reads N records of d bytes, computes sinusoid-anomaly features with stored sin/cos tables,
 * classifies by multinomial logistic (argmax, first max wins), writes one byte per record.
 * Weights: int32 magic 0x53463031, d, F, C, K; float32 mu[F], sd[F], W[F][C], b[C], SIN[K][d], COS[K][d]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x53463031) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], F = hd[2], C = hd[3], K = hd[4];
    if (d < 1 || d > 65536 || F != 11 || C < 2 || C > 256 || K != 8 ||
        nw != (long)(20 + 4 * (2 * (long)F + (long)F * C + C + 2L * K * d))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    const float *SIN = b + C, *COS = SIN + (long)K * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[4096], p[16];
    float sc[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double mean = 0.0; for (int j = 0; j < d; j++) mean += v[j]; mean /= d;
        double var = 0.0, m4 = 0.0, half;
        for (int j = 0; j < d; j++) { double c = v[j] - mean; var += c * c; m4 += c * c * c * c; }
        var /= d; m4 = m4 / d - 3.0 * var * var;
        double sd2 = var > 0 ? sqrt(var) : 0.0;
        half = 0.0; for (int j = 0; j < d / 2; j++) half += v[j]; half /= (d / 2);
        double half2 = 0.0; for (int j = d / 2; j < d; j++) half2 += v[j]; half2 /= (d - d / 2);
        half -= half2;
        double fres = 0.0, fdiff = 0.0;
        for (int j = 1; j + 1 < d; j++) {
            double r = v[j] - (v[j - 1] + v[j + 1]) / 2.0;
            if (r < 0) r = -r;
            if (r > fres) fres = r;
        }
        for (int j = 0; j + 1 < d; j++) {
            double r = v[j + 1] - v[j];
            if (r < 0) r = -r;
            if (r > fdiff) fdiff = r;
        }
        int sgn = v[0] > mean, nsc = 0;
        for (int j = 1; j < d; j++) { int s2 = v[j] > mean; if (s2 != sgn) nsc++; sgn = s2; }
        double ps[16], tot = 0.0, p1 = 0.0, p2 = 0.0;
        int kmax = 0;
        for (int q = 0; q < K; q++) {
            double s = 0.0, c = 0.0;
            const float *sr = SIN + (long)q * d, *cr = COS + (long)q * d;
            for (int j = 0; j < d; j++) { s += v[j] * sr[j]; c += v[j] * cr[j]; }
            ps[q] = s * s + c * c; tot += ps[q];
            if (ps[q] > ps[kmax]) kmax = q;
        }
        for (int q = 0; q < K; q++) {
            if (q == kmax) continue;
            if (ps[q] > p2) p2 = ps[q];
        }
        p1 = ps[kmax];
        if (tot > 0) { p1 /= tot; p2 /= tot; } else { p1 = p2 = 0.0; }
        double rest = 1.0 - p1 - p2; if (rest < 0) rest = 0; rest = sqrt(rest);
        double feat[11] = {mean, sd2, half, fres, fdiff, nsc / (double)(d - 1), p1, p2, (double)kmax, rest, m4 / (var * var + 1e-300)};
        for (int c2 = 0; c2 < C; c2++) {
            double s = b[c2];
            for (int f = 0; f < F; f++) s += ((feat[f] - mu[f]) / sd[f]) * W[(long)f * C + c2];
            sc[c2] = (float)s;
        }
        best = 0;
        for (int c2 = 1; c2 < C; c2++) if (sc[c2] > sc[best]) best = (unsigned char)c2;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```