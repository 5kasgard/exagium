```hypothesis
Family: label-specfeat — spectral/shape engineered features + linear classifier for the anomaly task.
Instead of learning per-byte-position tables (label-linear), compute per window: z-score spike max, best
split-point mean gap (level shift), full/half-window Goertzel spectra (amps, spectral entropy, out-of-peak
energy ratio, first-half vs second-half peak-frequency mismatch), plus squares. These directly match the
three injected anomaly types (spike, level shift, frequency change), especially frequency change, which a
per-byte linear table cannot represent because its phase/frequency varies. Weights = standardized logistic
regression trained with Adam; deterministic, seconds of runtime, tiny inference cost (~2k flops/item).
Result showing failure: dev accuracy <= label-linear's, or matching it with no cost advantage — then the
engineered features do not capture the anomaly modes better than the table baseline.
```

```python
"""label-specfeat: spectral + shape features -> linear softmax, for the anomaly window task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (x = b*8/255 - 4): mean, std, max|z|, max split-point mean gap (normalized),
out-of-peak spectral energy ratio, spectral entropy, first/second-half peak-frequency mismatch flag and
amplitude gap, Goertzel amplitudes f=1..8 (on z-scored signal), and squares of the six shape features.
Standardized 2-class softmax trained with Adam (lr 3e-3, L2 1e-4, batch 64, 100 epochs).
weights.bin: int32 magic 0x53464531, d, F, C; float32 mu[F], sd[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, NF, L = 1, 3e-3, 1e-4, 64, 100, 16, 64
MAGIC = 0x53464531


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    n, Ln = x.shape
    mu = x.mean(1)
    xc = x - mu[:, None]
    sd = np.sqrt((xc ** 2).mean(1))
    sd = np.maximum(sd, 1e-6)
    z = xc / sd[:, None]
    f2 = np.abs(z).max(1)
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(z, axis=1)], axis=1)
    ks = np.arange(8, Ln - 7)
    left = c[:, ks] / ks
    right = (c[:, Ln][:, None] - c[:, ks]) / (Ln - ks)
    f3 = (np.abs(left - right) * np.sqrt(ks * (Ln - ks) / float(Ln))).max(1)
    i = np.arange(Ln)
    ang = -2j * math.pi * np.outer(np.arange(1, NF + 1), i) / Ln
    A = np.abs((z[:, None, :] * np.exp(ang)[None]).sum(2)) * 2.0 / Ln  # (n, NF)
    p = A ** 2 / (A ** 2).sum(1, keepdims=True)
    best = A.argmax(1)
    Ab = A[np.arange(n), best]
    f4 = np.sqrt(np.maximum((A ** 2).sum(1) - Ab ** 2, 0.0)) / (Ab + 1e-12)
    f5 = -(p * np.log(p + 1e-12)).sum(1) / math.log(NF)
    h = Ln // 2
    angh = -2j * math.pi * np.outer(np.arange(1, NF + 1), np.arange(h)) / h
    A1 = np.abs((z[:, :h][:, None, :] * np.exp(angh)[None]).sum(2)) * 2.0 / h
    A2 = np.abs((z[:, h:][:, None, :] * np.exp(angh)[None]).sum(2)) * 2.0 / h
    b1, b2 = A1.argmax(1), A2.argmax(1)
    f6 = (b1 != b2).astype(np.float64)
    a1 = A1[np.arange(n), b1]
    a2 = A2[np.arange(n), b2]
    f7 = np.abs(a1 - a2) / (a1 + a2 + 1e-12)
    base = np.stack([mu, sd, f2, f3, f4, f5, f6, f7], axis=1)
    sq = base[:, 2:8] ** 2
    return np.concatenate([base, A[:, :8], sq], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == L
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X.astype(np.float64) * 8.0 / 255.0 - 4.0)
    n, K = F.shape
    fm, fsd = F.mean(0), F.std(0)
    fsd = np.maximum(fsd, 1e-6)
    Z = ((F - fm) / fsd).astype(np.float32)
    W = np.zeros((K, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    rng = np.random.default_rng(SEED)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy = Z[idx], y[idx]
            S = zz @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P = (P / len(yy)).astype(np.float32)
            gW = zz.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            for p_, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p_ -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += fm.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specfeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x53464531, d, F, C + float32 mu[F], sd[F], W[F*C], b[C]), computes the same
 * spectral/shape features as train.py per 64-byte record, and writes the argmax class byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L 64
#define NF 16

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

static void features(const unsigned char *xb, int d, double *fv) {
    double x[L], z[L], cs[L + 1], A[NF], A1[NF], A2[NF];
    double mu = 0.0, sd = 0.0, psum = 0.0, H = 0.0;
    int i, f, best = 0, bb1 = 0, bb2 = 0;
    for (i = 0; i < d; i++) { x[i] = xb[i] * 8.0 / 255.0 - 4.0; mu += x[i]; }
    mu /= d;
    for (i = 0; i < d; i++) { x[i] -= mu; sd += x[i] * x[i]; }
    sd = sqrt(sd / d); if (sd < 1e-6) sd = 1e-6;
    cs[0] = 0.0;
    double f2 = 0.0;
    for (i = 0; i < d; i++) { z[i] = x[i] / sd; cs[i + 1] = cs[i] + z[i]; if (fabs(z[i]) > f2) f2 = fabs(z[i]); }
    double f3 = 0.0;
    for (int k = 8; k <= d - 8; k++) {
        double lf = cs[k] / k, rt = (cs[d] - cs[k]) / (d - k);
        double v = fabs(lf - rt) * sqrt((double)k * (d - k) / d);
        if (v > f3) f3 = v;
    }
    for (f = 0; f < NF; f++) {
        double re = 0.0, im = 0.0;
        for (i = 0; i < d; i++) {
            double th = 2.0 * M_PI * (f + 1) * i / d;
            re += z[i] * cos(th); im -= z[i] * sin(th);
        }
        A[f] = 2.0 * sqrt(re * re + im * im) / d;
        psum += A[f] * A[f];
        if (A[f] > A[best]) best = f;
    }
    double Ab = A[best], rest = 0.0;
    for (f = 0; f < NF; f++) {
        double p = A[f] * A[f] / psum;
        H -= p * log(p + 1e-12);
        if (f != best) rest += A[f] * A[f];
    }
    double f4 = sqrt(rest < 0.0 ? 0.0 : rest) / (Ab + 1e-12);
    double f5 = H / log(NF);
    int h = d / 2;
    double a1m = 0.0, a2m = 0.0;
    for (f = 0; f < NF; f++) {
        double r1 = 0.0, i1 = 0.0, r2 = 0.0, i2 = 0.0;
        for (i = 0; i < h; i++) {
            double th = 2.0 * M_PI * (f + 1) * i / h;
            r1 += z[i] * cos(th); i1 -= z[i] * sin(th);
            r2 += z[h + i] * cos(th); i2 -= z[h + i] * sin(th);
        }
        A1[f] = 2.0 * sqrt(r1 * r1 + i1 * i1) / h;
        A2[f] = 2.0 * sqrt(r2 * r2 + i2 * i2) / h;
        if (A1[f] > A1[bb1]) bb1 = f;
        if (A2[f] > A2[bb2]) bb2 = f;
    }
    double f6 = bb1 != bb2 ? 1.0 : 0.0;
    double f7 = fabs(A1[bb1] - A2[bb2]) / (A1[bb1] + A2[bb2] + 1e-12);
    int K = 0;
    fv[K++] = mu; fv[K++] = sd; fv[K++] = f2; fv[K++] = f3; fv[K++] = f4; fv[K++] = f5; fv[K++] = f6; fv[K++] = f7;
    for (f = 0; f < 8; f++) fv[K++] = A[f];
    for (f = 2; f < 8; f++) fv[K++] = fv[f] * fv[f];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wb = (float *)slurp(argv[1], &nw);
    int32_t magic; memcpy(&magic, wb, 4);
    int32_t hdr[3]; memcpy(hdr, wb + 1, 12);
    int d = hdr[0], F = hdr[1], C = hdr[2];
    if (nw < 16 || magic != 0x53464531) { fprintf(stderr, "bad weights\n"); return 3; }
    if (d != L || C < 1 || C > 256 || F != 22 ||
        nw != 16L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = wb + 4, *fsd = mu + F, *W = fsd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, fv);
        for (int f = 0; f < F; f++) fv[f] = (fv[f] - mu[f]) / fsd[f];
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int f = 0; f < F; f++) sc += W[(long)f * C + c] * fv[f];
            s[c] = (float)sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```