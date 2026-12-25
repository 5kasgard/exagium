```hypothesis
Family: label-statfeat — handcrafted time/spectral features per 64-sample window (decoded bytes), scored by a
small L2-regularized softmax regression trained in numpy.
Why: anomalies here are structural, not pointwise — spikes give huge |first difference|, level shifts shift the
window mean and low-frequency energy, frequency changes move DFT mass between bins. A few dozen physically
motivated features linearly separate these far better than 64 z-scored raw bytes (label-linear's view), with
far fewer parameters, so it should beat label-linear on dev accuracy at ~10x lower per-item cost.
Failure mode: if the quantized noise already carries everything a linear model needs, dev accuracy will be
within noise of label-linear (or below); then this family adds no value and should be dropped.
```
```python
"""label-statfeat: handcrafted window statistics + DFT bin energies, softmax regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per d-byte record (d from card, uses first 64 if d>=64):
  mean, std, min, max, range, mean|d1|, max|d1|, mean|x^2| vs mean^2 (energy), then DFT magnitudes
  |X_r|/d for r = 1..12 (Goertzel-style via recurrence in C; closed form in numpy).
Weights file: int32 magic 0x53544631, F (features), C (classes); float32 W[F][C], b[C]."""
import json, struct, sys
import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 4000
NF = 8 + 12  # 8 scalar stats + 12 DFT magnitudes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8
    x = X[:, :64].astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    f = np.empty((n, NF))
    f[:, 0] = x.mean(1)
    f[:, 1] = x.std(1)
    f[:, 2] = x.min(1)
    f[:, 3] = x.max(1)
    f[:, 4] = x.max(1) - x.min(1)
    d1 = np.abs(np.diff(x, axis=1))
    f[:, 5] = d1.mean(1)
    f[:, 6] = d1.max(1)
    f[:, 7] = np.sqrt((x * x).mean(1))
    t = np.arange(d, dtype=np.float64)
    ang = 2.0 * np.pi * np.outer(t, np.arange(1, 13)) / d
    cos = np.cos(ang); sin = np.sin(ang)
    for r in range(12):
        c = (x * cos[:, r]).sum(1)
        s = (x * sin[:, r]).sum(1)
        f[:, 8 + r] = np.sqrt(c * c + s * s) / d
    mu = f.mean(0); sd = f.std(0); sd[sd == 0] = 1.0
    return (f - mu) / sd, mu, sd


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F, mu, sd = features(X)
    n = F.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((NF, C)); b = np.zeros(C)
    Y = np.eye(C)[y]
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = F @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = F.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53544631, NF, C, 0)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statfeat: ./infer weights.bin in.rec N
 * Recomputes the same features in C (double), applies stored standardization, softmax-linear scoring.
 * Weights: int32 magic 0x53544631, NF, C, pad; float32 W[NF][C], b[C], mu[NF], sd[NF]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 20
#define MAXD 64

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
    if (nw < 16 || hd[0] != 0x53544631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != NF || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F * C + C + 2L * F)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)F * C;
    const float *mu = b + C, *sd = mu + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double cosT[12][MAXD], sinT[12][MAXD];
    for (int r = 0; r < 12; r++)
        for (int t = 0; t < MAXD; t++) {
            double a = 2.0 * M_PI * (r + 1) * t / MAXD;
            cosT[r][t] = cos(a); sinT[r][t] = sin(a);
        }
    double f[NF]; float s[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, need 64\n", i, k); return 3; }
        double xv[MAXD];
        for (int t = 0; t < 64; t++) xv[t] = xi[t] * (8.0 / 255.0) - 4.0;
        double mean = 0, m2 = 0, mn = xv[0], mx = xv[0], mad1 = 0, md1 = 0, en = 0;
        for (int t = 0; t < 64; t++) {
            mean += xv[t]; en += xv[t] * xv[t];
            if (xv[t] < mn) mn = xv[t];
            if (xv[t] > mx) mx = xv[t];
        }
        mean /= 64.0;
        for (int t = 0; t < 64; t++) m2 += (xv[t] - mean) * (xv[t] - mean);
        double sdv = sqrt(m2 / 64.0);
        for (int t = 0; t < 63; t++) {
            double a = fabs(xv[t + 1] - xv[t]);
            mad1 += a; if (a > md1) md1 = a;
        }
        mad1 /= 63.0;
        f[0] = mean; f[1] = sdv; f[2] = mn; f[3] = mx; f[4] = mx - mn;
        f[5] = mad1; f[6] = md1; f[7] = sqrt(en / 64.0);
        for (int r = 0; r < 12; r++) {
            double c = 0, sn = 0;
            for (int t = 0; t < 64; t++) { c += xv[t] * cosT[r][t]; sn += xv[t] * sinT[r][t]; }
            f[8 + r] = sqrt(c * c + sn * sn) / 64.0;
        }
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int j = 0; j < NF; j++) {
                double v = (f[j] - (double)mu[j]) / ((double)sd[j] != 0.0 ? (double)sd[j] : 1.0);
                z += v * W[(long)j * C + c];
            }
            s[c] = (float)z;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```