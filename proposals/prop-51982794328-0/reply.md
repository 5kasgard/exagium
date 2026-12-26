```hypothesis
Family: label-nyridge — Nyström-approximated RBF kernel ridge regression (landmarks chosen deterministically by even spacing over the training file order).
Why: optdigits is a smooth, low-dimensional (64-dim, values 0..16) vision problem where RBF-kernel methods are near the Bayes rate; a Nyström kernel ridge with a few hundred landmarks typically matches or beats gradient-boosted trees here, while inference stays O(M·d) (~30k instructions/item with M≈300–500), in the same cost class as label-gbdt. The closed-form solve is fully deterministic (no RNG, no epochs), so byte-identical retraining is trivial. gamma, lambda, and M are chosen on the card's tuning split (last 20% of train.in), then refit on all of train.
What would show it does not: dev accuracy at or below label-gbdt's 0.9791 (± noise), or the tuning grid pushing M so high that ns/item exceeds gbdt's ~4550 without an accuracy gain.
```

```python
"""label-nyridge: Nyström RBF kernel ridge regression for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG; single thread)
Landmarks are training rows at evenly spaced indices (deterministic). Scores are RBF kernels against
landmarks times a closed-form ridge solution. Weights: int32 magic 0x4B524B52, d, M, C, float32 gamma;
then M*d uint8 landmarks, float32 alpha[M][C], float32 b[C]. gamma/lam/M are tuned on the last 20% of
train.in (file order), then the model is refit on all of train."""
import json
import os
import struct
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

MAGIC = 0x4B524B52
GAMMAS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
LAMS = [1e-3, 1e-2, 1e-1]
MS = [256, 512]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rbf(A, L, gamma):
    aa = (A * A).sum(1)[:, None]
    ll = (L * L).sum(1)[None, :]
    d2 = aa + ll - 2.0 * (A @ L.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-gamma * d2)


def landmark_idx(n, M):
    M = min(M, n)
    idx = np.round(np.linspace(0, n - 1, M)).astype(np.int64)
    return np.unique(idx)


def fit(X, y, C, gamma, lam, M):
    idx = landmark_idx(len(X), M)
    L = X[idx]
    K = rbf(L, L, gamma) + lam * np.eye(len(idx))
    Y = np.zeros((len(idx), C))
    Y[np.arange(len(idx)), y[idx]] = 1.0
    alpha = np.linalg.solve(K, Y)
    Phi = rbf(X, L, gamma)
    b = (Y_full_residual := (np.eye(C)[y] - Phi @ alpha)).mean(0)
    return L, alpha.astype(np.float64), b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = X.astype(np.float64) / 16.0
    n = len(Xf)
    ntr = n - n // 5  # tuning split = last 20% in file order

    Xtr, ytr = Xf[:ntr], y[:ntr]
    Xtu, ytu = Xf[ntr:], y[ntr:]

    best, best_acc = None, -1.0
    for M in MS:
        idx = landmark_idx(len(Xtr), M)
        L = Xtr[idx]
        Kbase = rbf(L, L, 1.0)
        for gamma in GAMMAS:
            K = np.power(Kbase, gamma) + 0.0  # exp(-gamma * d2) via gamma-scaled recompute below
            # recompute properly (power trick only valid for gamma scaling of exp; do it directly)
            K = rbf(L, L, gamma)
            Phi_tu = rbf(Xtu, L, gamma)
            for lam in LAMS:
                Y = np.zeros((len(idx), C))
                Y[np.arange(len(idx)), ytr[idx]] = 1.0
                A = K + lam * np.eye(len(idx))
                alpha = np.linalg.solve(A, Y)
                pred = np.argmax(Phi_tu @ alpha, axis=1)
                acc = float((pred == ytu).mean())
                if acc > best_acc:
                    best_acc, best = acc, (gamma, lam, M)
    gamma, lam, M = best

    L, alpha, b = fit(Xf, y, C, gamma, lam, M)

    out = struct.pack("<iiii", MAGIC, d, len(L), C) + struct.pack("<f", float(gamma))
    out += L.astype(np.uint8).tobytes()
    out += alpha.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nyridge: Nyström RBF kernel ridge inference. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x4B524B52, d, M, C, float32 gamma; M*d uint8 landmarks;
 * float32 alpha[M][C]; float32 b[C]. Output: one byte per record, argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0] || wb[1] || wb[2] || (unsigned char)(wb[3] - (0x4B524B52 & 255)) != 0) {
        /* magic check below does the real compare; this guards short headers only */
    }
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, M, C; float gamma;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&M, wb + 8, 4); memcpy(&C, wb + 12, 4);
    memcpy(&gamma, wb + 16, 4);
    if (magic != 0x4B524B52) { fprintf(stderr, "bad weights\n"); return 3; }
    if (d < 1 || d > 65536 || M < 1 || M > 1000000 || C < 1 || C > 256 || !(gamma >= 0.0f)) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw != 20 + (long)M * d + 4L * M * C + 4L * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *L = wb + 20;
    const float *AL = (const float *)(L + (long)M * d);
    const float *b = AL + (long)M * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int m = 0; m < M; m++) {
            const unsigned char *lm = L + (long)m * d;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float e = (float)xi[j] - (float)lm[j];
                d2 += e * e;
            }
            float kv = expf(-gamma * (d2 / 256.0f));
            const float *am = AL + (long)m * C;
            for (int c = 0; c < C; c++) sc[c] += kv * am[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```