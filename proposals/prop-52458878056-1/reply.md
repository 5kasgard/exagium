```hypothesis
Family: label-feat — handcrafted anomaly features + L2 logistic regression (no existing family does this).
The three injected anomalies have strong, known signatures on the per-position z-scored window:
spikes saturate the byte range (huge max|z| and max first difference), level shifts appear as a
second-half minus first-half mean offset, and frequency changes redistribute periodogram energy.
A logistic model on ~22 such features (moments, diff stats, half-mean gap, log powers at k=1..16)
should separate classes far better than 64 per-byte linear terms, which must learn the temporal
structure implicitly. I tune only the decision threshold on the tuning split (last 20% of train.in),
as the contract allows. Disconfirming result: dev accuracy at or below label-linear's (i.e. no gain
over ~0.90 majority-adjacent performance), which would mean the features miss the injected patterns.
Cost: O(64*22) multiply-adds per item, comparable to the table model, no large weight tables.
```

```python
"""label-feat: handcrafted anomaly features + L2 logistic regression for byte-window label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Per-position z-score the window (mu/sd stored), then features: mean, std, max/mean |first diff|,
second-half minus first-half mean, max|z|, and log periodogram powers at k=1..16 cycles/window.
Full-batch Adam on weighted softmax cross-entropy (positives upweighted); the decision threshold
is tuned ONLY on the card's tuning split (last 20% of train.in, file order).
Weights: int32 magic 0x31525446, F, C, 0; then float32 mu[d], sd[d], fmu[F], fsd[F], W[F][C], b[C], thr."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31525446
NFREQ = 16
ITERS, LR, L2 = 3000, 0.05, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Z):
    d1 = np.abs(np.diff(Z, axis=1))
    half = Z.shape[1] // 2
    cols = [Z.mean(1), Z.std(1), d1.max(1), d1.mean(1),
            Z[:, half:].mean(1) - Z[:, :half].mean(1), np.abs(Z).max(1)]
    t = np.arange(Z.shape[1])
    for k in range(1, NFREQ + 1):
        ang = 2.0 * math.pi * k * t / Z.shape[1]
        a = Z @ np.cos(ang)
        b = Z @ np.sin(ang)
        cols.append(np.log(a * a + b * b + 1e-6))
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    F = feats((X - mu) / sd)
    nf = F.shape[1]
    fmu = F.mean(0)
    fsd = F.std(0)
    fsd = np.where(fsd < 1e-8, 1.0, fsd)
    Zf = (F - fmu) / fsd
    W = np.zeros((nf, C))
    b = np.zeros(C)
    n1 = max(int((y == 1).sum()), 1)
    w = np.where(y == 1, (n - n1) / n1, 1.0)
    w /= w.mean()
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Zf @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        P *= (w / n)[:, None]
        gW = Zf.T @ P + L2 * W
        gb = P.sum(0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # threshold tuned on the tuning split only (last 20% of train.in, file order)
    S = Zf @ W + b
    p1 = 1.0 / (1.0 + np.exp(-(S[:, 1] - S[:, 0])))
    ts = int(n * 0.8)
    yt, pt = y[ts:], p1[ts:]
    best_t, best_a = 0.5, ((pt < 0.5).astype(np.int64) == yt).mean()
    for thr in np.arange(0.02, 1.0, 0.02):
        a = ((pt >= thr).astype(np.int64) == yt).mean()
        if a > best_a + 1e-12:
            best_a, best_t = a, float(thr)
    out = struct.pack("<4i", MAGIC, nf, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += struct.pack("<f", best_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat: handcrafted anomaly features + logistic. ./infer weights.bin in.rec N
 * Input records are d bytes; output is one byte (0 or 1). Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAXD 4096
#define MAXF 256

static const double PI = 3.14159265358979323846;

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
    if (nw < 16 || hd[0] != 0x31525446) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > MAXD || F < 7 || F > MAXF || C != 2 ||
        nw != 16 + 4L * (2L * d + 2L * F + (long)F * C + C + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *fmu = sd + d;
    const float *fsd = fmu + F;
    const float *W = fsd + F;
    const float *bb = W + (long)F * C;
    float thr;
    memcpy(&thr, bb + C, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    static double z[MAXD], fv[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double sum = 0.0;
        for (int j = 0; j < d; j++) { z[j] = ((double)xi[j] - mu[j]) / sd[j]; sum += z[j]; }
        double mean = sum / d, var = 0.0, s1 = 0.0, s2 = 0.0, amax = 0.0;
        for (int j = 0; j < d; j++) {
            double e = z[j] - mean; var += e * e;
            if (j < d / 2) s1 += z[j]; else s2 += z[j];
            e = fabs(z[j]); if (e > amax) amax = e;
        }
        double dmax = 0.0, dsum = 0.0;
        for (int j = 1; j < d; j++) {
            double e = fabs(z[j] - z[j - 1]);
            if (e > dmax) dmax = e;
            dsum += e;
        }
        fv[0] = mean;
        fv[1] = sqrt(var / d);
        fv[2] = dmax;
        fv[3] = dsum / (d - 1);
        fv[4] = s2 / (d - d / 2) - s1 / (d / 2);
        fv[5] = amax;
        for (int kk = 1; kk <= F - 6; kk++) {
            double a = 0.0, b = 0.0;
            for (int j = 0; j < d; j++) {
                double ang = 2.0 * PI * kk * j / d;
                a += z[j] * cos(ang);
                b += z[j] * sin(ang);
            }
            fv[5 + kk] = log(a * a + b * b + 1e-6);
        }
        double s[2];
        for (int c = 0; c < 2; c++) s[c] = bb[c];
        for (int j = 0; j < F; j++) {
            double v = (fv[j] - fmu[j]) / fsd[j];
            s[0] += W[(long)j * 2] * v;
            s[1] += W[(long)j * 2 + 1] * v;
        }
        double p1 = 1.0 / (1.0 + exp(-(s[1] - s[0])));
        unsigned char out = p1 > (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(x);
    free(hd);
    return 0;
}
```