```hypothesis
Family: label-difflin — a linear scorer over three table-quantized feature groups of the fixed-size byte window: raw byte values (per-position one-hot, like label-linear), first temporal differences, and second temporal differences (each clipped to [-255,255], one-hot into a 511-bin table per position). Training is plain deterministic full-batch softmax logistic regression with Adam; the decision threshold for C=2 is tuned only on the tuning split (last 20% of train.in) and retrained on all of train.
Why it should do well: all three injected anomaly types are local-derivative events — an injected spike makes two huge first-differences and one huge second-difference, a level shift makes one huge first-difference, and a frequency change raises the first/second-difference energy across the window — while the smooth noisy sinusoid baseline stays small. Raw-value features alone (label-linear) see mostly overlapping marginal distributions; difference features separate the classes almost linearly, so the model should beat label-linear at nearly the same per-item cost (one extra int subtract and a table lookup per position).
Falsification: if dev accuracy of difflin is not above label-linear (and not clearly above the 0.895 majority floor), the anomaly signal is not captured by local differences and the family should be dropped.
```

```python
"""label-difflin: linear scorer over raw bytes + first/second temporal differences.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per position: byte value (256 bins), first diff clipped to [-255,255] (511 bins),
second diff clipped to [-255,255] (511 bins). Softmax logistic regression, full-batch Adam.
Weights: int32 magic 0x464C4431, d, C, use_thr; float32 T0[d][256][C], T1[d-1][511][C],
T2[d-2][511][C], b[C], thr. For C==2 predict 1 iff (s1-s0) > thr (thr tuned on the tuning
split = last 20% of train.in in file order; final model retrained on all of train)."""
import json, struct, sys

import numpy as np

SEED = 1
ITERS, LR, L2 = 600, 0.05, 1e-4
MAGIC = 0x464C4431


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_Z(X, d):
    n = len(X)
    x = X.astype(np.int32)
    r1 = np.diff(x, axis=1)
    r2 = np.diff(r1, axis=1)
    i1 = np.clip(r1, -255, 255) + 255
    i2 = np.clip(r2, -255, 255) + 255
    k0, k1, k2 = d * 256, (d - 1) * 511, (d - 2) * 511
    Z = np.zeros((n, k0 + k1 + k2), np.float32)
    rows = np.arange(n)
    for j in range(d):
        Z[rows, j * 256 + X[:, j]] = 1.0
    for j in range(d - 1):
        Z[rows, k0 + j * 511 + i1[:, j]] = 1.0
    for j in range(d - 2):
        Z[rows, k0 + k1 + j * 511 + i2[:, j]] = 1.0
    return Z


def fit(Z, y, C):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y] = 1.0
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)

    # tuning split: last 20% of train.in in file order
    n_tune = n - (4 * n) // 5
    Zt, yt = build_Z(X[n - n_tune:], d), y[n - n_tune:]
    Wt, bt = fit(Zt, yt, C)
    thr = 0.0
    if C == 2:
        S = Zt @ Wt + bt
        margin = (S[:, 1] - S[:, 0]).astype(np.float64)
        best = (-1.0, 0.0, 0.0)
        for tv in np.arange(-2.0, 2.0001, 0.05):
            acc = float(np.mean((margin > tv).astype(np.int64) == yt))
            key = (acc, -abs(tv), -tv)  # accuracy, then closest to 0, then smaller t
            if key > best:
                best = (acc, -abs(tv), -tv)
                thr = float(tv)

    # final training on all of train
    Z = build_Z(X, d)
    W, b = fit(Z, y, C)

    k0, k1, k2 = d * 256, (d - 1) * 511, (d - 2) * 511
    T0 = W[:k0].reshape(d, 256, C)
    T1 = W[k0:k0 + k1].reshape(d - 1, 511, C)
    T2 = W[k0 + k1:].reshape(d - 2, 511, C)
    use_thr = 1 if C == 2 else 0
    out = struct.pack("<4ii", MAGIC, d, C, use_thr, 0)
    out += T0.astype("<f4").tobytes()
    out += T1.astype("<f4").tobytes()
    out += T2.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += struct.pack("<f", thr if use_thr else 0.0)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-difflin: ./infer weights.bin in.rec N
 * Scores each d-byte record with per-position tables over raw bytes, first and second
 * temporal differences. Output: one byte, the class. For C==2 with use_thr, predicts 1
 * iff (s1 - s0) > thr. Format: see train.py. */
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

static int clamp255(int v) { return v < -255 ? -255 : (v > 255 ? 255 : v); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "\x31\x44\x4c\x46", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, C, use_thr, spare;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4);
    memcpy(&use_thr, wb + 12, 4); memcpy(&spare, wb + 16, 4);
    if (d < 3 || C < 1 || C > 256 || use_thr < 0 || use_thr > 1) { fprintf(stderr, "bad weights\n"); return 3; }
    long nf = (long)d * 256 * C + (long)(d - 1) * 511 * C + (long)(d - 2) * 511 * C + C + 1;
    if (nw != 20 + 4L * nf) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T0 = (const float *)(wb + 20);
    const float *T1 = T0 + (long)d * 256 * C;
    const float *T2 = T1 + (long)(d - 1) * 511 * C;
    const float *b = T2 + (long)(d - 2) * 511 * C;
    float thr = 0.0f;
    if (use_thr) memcpy(&thr, b + C, 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * (size_t)C);
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = b[c];
        int prev = 0, prev1 = 0;
        for (int j = 0; j < d; j++) {
            const float *t0 = T0 + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) s[c] += t0[c];
            int r1 = (int)xi[j] - prev; prev = xi[j];
            int c1 = clamp255(r1);
            const float *t1 = T1 + ((long)j * 511 + (c1 + 255)) * C;
            for (int c = 0; c < C; c++) s[c] += t1[c];
            if (j > 0) {
                int r2 = r1 - prev1; prev1 = r1;
                int c2 = clamp255(r2);
                const float *t2 = T2 + ((long)(j - 1) * 511 + (c2 + 255)) * C;
                for (int c = 0; c < C; c++) s[c] += t2[c];
            }
        }
        if (C == 2 && use_thr) {
            best = (s[1] - s[0] > thr) ? 1 : 0;
        } else {
            best = 0;
            for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```