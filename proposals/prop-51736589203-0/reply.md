```hypothesis
Family: label-anofeat — hand-crafted anomaly features (level, spread, max standardized excursion, half-window mean shift, spectral residual after removing the best single sinusoid among k=1..4, roughness) + standardized multinomial logistic regression with a decision threshold tuned on the card's tuning split (last 20% of train.in).
Why: the anomalies are physically structured (spike, +6sd level shift, frequency change on a 64-sample sinusoid); these six features separate all three mechanisms from clean windows far better than 64 per-byte linear table weights, while using only 6 features gives a very low per-item cost in infer.c (a few hundred flops, no 64x256 table walk).
Cost: ~60 float ops + 4 short DFT dot products per item; weights file < 200 bytes.
Falsification: if tuning-split accuracy of the logistic head on these features does not beat the majority floor by a clear margin, or the runner shows dev accuracy <= label-linear, the feature family fails (e.g. anomalies not separable in this feature space) and the family should be dropped.
```

```python
"""label-anofeat: six anomaly features per 64-byte window + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features (double precision): mean; std; max|x-mean|/std; |mean(first32)-mean(last32)|/std;
1 - best sinusoid power among k=1..4 / total power (mean removed); mean|diff|/std.
Full-batch Adam softmax regression, L2 and log-odds threshold tuned on the tuning split
(last 20% of train.in in file order), then refit on all of train.
Weights format: int32 magic 0x414E4F46, F, C; float32 thr, mu[F], sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, F, C = 0x414E4F46, 6, 2
L2S = [1e-4, 1e-3, 1e-2, 1e-1]
THRS = [-1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5]
STEPS, LR = 3000, 0.05


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mu = x.mean(axis=1)
    xc = x - mu[:, None]
    sd = np.sqrt((xc * xc).mean(axis=1))
    sdp = np.maximum(sd, 1e-6)
    f2 = np.abs(xc).max(axis=1) / sdp
    f3 = np.abs(xc[:, :32].mean(axis=1) - xc[:, 32:].mean(axis=1)) / sdp
    total = np.maximum((xc * xc).sum(axis=1), 1e-12)
    t = np.arange(64, dtype=np.float64)
    best = np.zeros(len(x))
    for k in range(1, 5):
        ang = 2.0 * np.pi * k * t / 64.0
        re = (xc * np.cos(ang)).sum(axis=1)
        im = (xc * np.sin(ang)).sum(axis=1)
        best = np.maximum(best, 2.0 * (re * re + im * im))
    f4 = np.maximum(1.0 - best / total, 0.0)
    f5 = np.abs(np.diff(x, axis=1)).mean(axis=1) / sdp
    return np.stack([mu, sd, f2, f3, f4, f5], axis=1)


def fit(Z, y, l2):
    n, f = Z.shape
    W = np.zeros((f, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s = s - s.max(axis=1, keepdims=True)
        P = np.exp(s); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + l2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    A = feats(X)
    cut = n - n // 5  # tuning split: last 20% in file order
    best = (-1.0, L2S[0], 0.0)
    for l2 in L2S:
        Zf = A[:cut]; yf = y[:cut]
        m, s = Zf.mean(axis=0), Zf.std(axis=0); s = np.maximum(s, 1e-9)
        W, b = fit((Zf - m) / s, yf, l2)
        Zt = (A[cut:] - m) / s
        margin = (Zt @ W + b)[:, 1] - (Zt @ W + b)[:, 0]
        for thr in THRS:
            acc = float(((margin > thr).astype(np.int64) == y[cut:]).mean())
            if acc > best[0] + 1e-12 or (acc == best[0] and l2 < best[1]):
                best = (acc, l2, thr)
    _, l2, thr = best
    m, s = A.mean(axis=0), A.std(axis=0); s = np.maximum(s, 1e-9)
    W, b = fit((A - m) / s, y, l2)
    out = struct.pack("<3i", MAGIC, F, C)
    out += np.array([thr] + list(m) + list(s) + list(W.reshape(-1)) + list(b), dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Six anomaly features per 64-byte record, standardized, linear softmax scores,
 * class 1 iff score1 - score0 >= thr. Weights format: see train.py
 * (int32 magic 0x414E4F46, F, C; float32 thr, mu[F], sd[F], W[F*C], b[C]). */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void features(const unsigned char *b, int d, double *f) {
    double mu = 0.0;
    for (int i = 0; i < d; i++) mu += (double)b[i] / 255.0 * 8.0 - 4.0;
    mu /= d;
    double sd = 0.0, mx = 0.0, rough = 0.0, m1 = 0.0, m2 = 0.0;
    int h = d / 2;
    for (int i = 0; i < d; i++) {
        double x = (double)b[i] / 255.0 * 8.0 - 4.0, xc = x - mu;
        sd += xc * xc;
        double ax = fabs(xc); if (ax > mx) mx = ax;
        rough += fabs(i ? x - ((double)b[i-1] / 255.0 * 8.0 - 4.0) : 0.0);
        if (i < h) m1 += xc; else m2 += xc;
    }
    sd = sqrt(sd / d);
    double sdp = sd > 1e-6 ? sd : 1e-6;
    rough /= d > 1 ? d - 1 : 1;
    double total = sd * sd * d; if (total < 1e-12) total = 1e-12;
    double best = 0.0;
    for (int k = 1; k <= 4; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < d; i++) {
            double ang = 2.0 * M_PI * k * i / d, xc = (double)b[i] / 255.0 * 8.0 - 4.0 - mu;
            re += xc * cos(ang); im += xc * sin(ang);
        }
        double p = 2.0 * (re * re + im * im);
        if (p > best) best = p;
    }
    f[0] = mu; f[1] = sd; f[2] = mx / sdp;
    f[3] = fabs(m1 - m2) / h / sdp;
    f[4] = 1.0 - best / total; if (f[4] < 0.0) f[4] = 0.0;
    f[5] = rough / sdp;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 64 || C != 2 || nw != 12 + 4L * (1 + 2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w = (const float *)(hd + 3);
    double thr = w[0];
    const float *mu = w + 1, *sd = w + 1 + F, *W = w + 1 + 2 * F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    double z[64], s[2];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, 64, fv);
        for (int j = 0; j < F; j++) {
            double d = sd[j] > 0 ? sd[j] : 1.0f;
            z[j] = (fv[j] - mu[j]) / d;
        }
        for (int c = 0; c < C; c++) {
            double a = b[c];
            for (int j = 0; j < F; j++) a += z[j] * W[(long)j * C + c];
            s[c] = a;
        }
        out = (s[1] - s[0] >= thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```