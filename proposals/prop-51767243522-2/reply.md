```hypothesis
Family: label-sigfit — a hand-crafted signal-statistics feature set fed to a logistic model, exported as a small float table.
The anomalies are defined generatively: an injected spike (+-8 sd) shows up as extreme first/second differences and max deviation; a level shift as a first-half vs second-half mean gap; a frequency change as a shift in the dominant Fourier coefficient and unexplained residual energy after removing the strongest sinusoid. Eleven interpretable features (mean, std, max |x-mean|, max |d1|, max |d2|, 32/32 and 16/48 half-mean gaps, max Goertzel amplitude over k=1..12, argmax k, residual-energy fraction, k=1 amplitude) should separate the 10% positives far better than 64 per-byte linear table rows, which cannot express temporal comparisons cheaply. Training is deterministic full-batch Adam logistic regression (no RNG, so byte-identical reruns are trivial). Inference is 11 features + 22 multiplies per item, likely cheaper per item than the 64x256 table walk.
Failure evidence: dev accuracy at or below label-linear's (i.e., near the ~90% majority floor), meaning the features do not capture the injected anomaly types.
```

```python
"""label-sigfit: hand-crafted sinusoid/anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (on x = byte*8/255 - 4): mean, std, max|x-mean|, max|d1|, max|d2|,
mean(x[:32])-mean(x[32:]), mean(x[:16])-mean(x[48:]), max Goertzel amp k=1..12,
argmax k /12, residual-energy fraction (1 - 64*ampmax^2/E, clipped >=0), amp at k=1.
Weights: int32 magic 0x53474631, int32 m, int32 C, float32 mu[m], sd[m], W[m][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x53474631
KMAX, STEPS, LR, L2 = 12, 4000, 0.02, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    F = np.zeros((n, 11))
    mu = x.mean(1)
    F[:, 0] = mu
    F[:, 1] = x.std(1)
    F[:, 2] = np.abs(x - mu[:, None]).max(1)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    F[:, 3] = np.abs(d1).max(1)
    F[:, 4] = np.abs(d2).max(1)
    F[:, 5] = x[:, :32].mean(1) - x[:, 32:].mean(1)
    F[:, 6] = x[:, :16].mean(1) - x[:, 48:].mean(1)
    t = np.arange(64)
    amp = np.zeros((n, KMAX))
    for k in range(1, KMAX + 1):
        ang = 2.0 * np.pi * k * t / 64.0
        re = (x * np.cos(ang)).sum(1)
        im = (x * np.sin(ang)).sum(1)
        amp[:, k - 1] = np.hypot(re, im) / 32.0
    am = amp.max(1)
    F[:, 7] = am
    F[:, 8] = (amp.argmax(1) + 1) / 12.0
    E = np.maximum((x ** 2).sum(1), 1e-9)
    F[:, 9] = np.maximum(0.0, 1.0 - 64.0 * am ** 2 / E)
    F[:, 10] = amp[:, 0]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    m = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    W = np.zeros((m, C))
    b = np.zeros(C)
    mw = np.zeros_like(W); vw = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    n = len(y)
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        G = P / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mw = 0.9 * mw + 0.1 * gW; vw = 0.999 * vw + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, m, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfit: ./infer weights.bin in.rec N
 * Recomputes the 11 signal features per 64-byte window, z-scores them with the
 * stored stats, and emits the argmax class byte. Weights format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define KMAX 12
#define M 11

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void feats(const unsigned char *qb, double *F) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = qb[i] * (8.0 / 255.0) - 4.0;
    double mu = 0.0;
    for (int i = 0; i < D; i++) mu += x[i];
    mu /= D;
    double var = 0.0, maxdev = 0.0;
    for (int i = 0; i < D; i++) {
        double dv = x[i] - mu;
        var += dv * dv;
        double a = fabs(dv);
        if (a > maxdev) maxdev = a;
    }
    var /= D;
    F[0] = mu;
    F[1] = sqrt(var);
    F[2] = maxdev;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double dv = x[i + 1] - x[i];
        if (fabs(dv) > m1) m1 = fabs(dv);
    }
    for (int i = 0; i < D - 2; i++) {
        double dv = x[i + 2] - 2.0 * x[i + 1] + x[i];
        if (fabs(dv) > m2) m2 = fabs(dv);
    }
    F[3] = m1;
    F[4] = m2;
    double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
    for (int i = 0; i < 32; i++) { a += x[i]; c += x[32 + i]; }
    for (int i = 0; i < 16; i++) { b += x[i]; d += x[48 + i]; }
    F[5] = a / 32.0 - c / 32.0;
    F[6] = b / 16.0 - d / 16.0;
    double amp[KMAX], amax = -1.0;
    int kstar = 1;
    for (int k = 1; k <= KMAX; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < D; i++) {
            double ang = 2.0 * M_PI * k * i / 64.0;
            re += x[i] * cos(ang);
            im += x[i] * sin(ang);
        }
        amp[k - 1] = sqrt(re * re + im * im) / 32.0;
        if (amp[k - 1] > amax) { amax = amp[k - 1]; kstar = k; }
    }
    F[7] = amax;
    F[8] = kstar / 12.0;
    double E = 0.0;
    for (int i = 0; i < D; i++) E += x[i] * x[i];
    if (E < 1e-9) E = 1e-9;
    double r = 1.0 - 64.0 * amax * amax / E;
    F[9] = r > 0.0 ? r : 0.0;
    F[10] = amp[0];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, mi, ci;
    memcpy(&magic, wb, 4); memcpy(&mi, wb + 4, 4); memcpy(&ci, wb + 8, 4);
    if (magic != 0x53474631 || mi != M || ci < 1 || ci > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 12 + 4L * (2L * M + (long)M * ci + ci);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + M;
    const float *W = sd + M;
    const float *bb = W + (long)M * ci;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double F[M], s[256];
        feats(x + pos + 4, F);
        pos += 4 + k;
        for (int c = 0; c < ci; c++) {
            double v = bb[c];
            for (int j = 0; j < M; j++)
                v += ((F[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)j * ci + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < ci; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```