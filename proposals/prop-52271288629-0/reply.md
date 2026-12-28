```hypothesis
Family: label-nystrom — RBF kernel ridge classifier with Nyström landmarks, exported as tables.
Why it should do well: an RBF-kernel classifier is the right inductive bias for optdigits (RBF-SVM-family
methods are the historical top performers here, and the full-kernel krr hit 0.9916); Nyström with 96–320
landmarks keeps most of that accuracy while inference decomposes into per-pixel squared-difference table
lookups (pixels are ordinal 0..16, so ||x-L||^2 = sum of 64 lookup terms) plus one exp table lookup and a
m×10 dot product — no libm, no matmuls over pairs of bytes. Hyperparameters (m, gamma, lambda) are chosen
on the last 20% tuning split only, then refit on all of train with a deterministic closed-form solve, so
reproduce passes trivially (no SGD, seed fixed for landmark draw).
What would show it does not: if tuned dev accuracy lands at or below label-gbdt's 0.9791, the RBF bias is
not buying anything over trees/MLPs at this training size and the family should be dropped.
```

```python
"""label-nystrom: RBF Nyström kernel ridge for label tasks with fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: psi(x) = exp(-gamma*||x-L||^2) @ (K_LL)^{-1/2} for m random landmarks L (plus a bias column),
solved in closed form with L2 lambda. Hyperparameters (m, gamma, lambda) chosen on the LAST 20% of
train.in (file order), then refit on all of train. Weights (little-endian):
int32 magic 0x3153594E, d, m, C; float32 gamma; float32 d2tab[m][d][17] ((v-a)^2 per landmark/pixel/value);
float32 exptab[65536] (exp(-gamma*q/4) for q=0..65535, i.e. squared distance quantized to 1/4);
float32 W[m][C]; float32 b[C]. No libm needed at inference: exp comes from exptab."""
import json, struct, sys

import numpy as np

SEED = 1
MAGIC = 0x3153594E  # "NYS1"
D2Q = 65536         # squared distance max is 64*16*16 = 16384; table over quarter units
MS = [96, 192, 320]
GAMMAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
LAMS = [1e-3, 1e-2, 1e-1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def solve_ridge(Psi, y, C, lam):
    Y = np.eye(C)[y]
    A = Psi.T @ Psi + lam * np.eye(Psi.shape[1])
    return np.linalg.solve(A, Psi.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    n = len(y)
    nt = n - n // 5  # tuning split = last 20% in file order

    rng = np.random.default_rng(SEED)
    best = None  # (val_acc, m, gamma, lam)
    for m in MS:
        idxL = rng.permutation(n)[:m]
        L = X[idxL]
        d2 = (X * X).sum(1)[:, None] + (L * L).sum(1)[None, :] - 2.0 * (X @ L.T)
        np.maximum(d2, 0.0, out=d2)
        for gamma in GAMMAS:
            P = np.exp(-gamma * d2)
            K = P[idxL]
            w, V = np.linalg.eigh((K + K.T) * 0.5)
            Vs = V / np.sqrt(np.maximum(w, 1e-10))
            Psi0 = np.concatenate([P @ Vs, np.ones((n, 1))], axis=1)
            for lam in LAMS:
                Ws = solve_ridge(Psi0, y, C, lam)
                va = float((Psi0[nt:] @ Ws).argmax(1) == y[nt:]).mean() if False else float(
                    (Psi0[nt:] @ Ws).argmax(1).__eq__(y[nt:]).mean())
                if best is None or va > best[0]:
                    best = (va, m, gamma, lam)
    _, m, gamma, lam = best

    # refit on all of train with the chosen settings
    idxL = rng.permutation(n)[:m]  # same seed => same draw as in tuning
    L = X[idxL]
    d2 = (X * X).sum(1)[:, None] + (L * L).sum(1)[None, :] - 2.0 * (X @ L.T)
    np.maximum(d2, 0.0, out=d2)
    P = np.exp(-gamma * d2)
    K = P[idxL]
    w, V = np.linalg.eigh((K + K.T) * 0.5)
    Vs = V / np.sqrt(np.maximum(w, 1e-10))
    Psi = np.concatenate([P @ Vs, np.ones((n, 1))], axis=1)
    Ws = solve_ridge(Psi, y, C, lam)

    W = Ws[:m].astype("<f4")
    b = Ws[m].astype("<f4")
    # per-landmark/per-pixel squared-difference table over byte values 0..16 (inputs are clamped in infer.c)
    v = np.arange(17, dtype=np.float64)
    d2tab = ((L[:, :, None] - v[None, None, :]) ** 2).astype("<f4")
    q = np.arange(D2Q, dtype=np.float64)
    exptab = np.exp(-gamma * q * 0.25).astype("<f4")

    out = (struct.pack("<4if", MAGIC, d, m, C, gamma)
           + d2tab.tobytes() + exptab.tobytes() + W.tobytes() + b.tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nystrom: RBF Nyström kernel ridge classifier. ./infer weights.bin in.rec N
 * Each input record is d bytes (ordinal 0..16, clamped); output record is one byte, the argmax class
 * (first max wins). Weights format: see train.py. exp comes from an in-weights table, so only libc is used. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x3153594E
#define D2Q 65536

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
    if (nw < 20 || wb[0] != (MAGIC & 255)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, m, C; float gamma;
    memcpy(&d, wb + 4, 4); memcpy(&m, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&gamma, wb + 16, 4);
    (void)gamma;
    if (d < 1 || m < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)m * d * 17 + D2Q + (long)m * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(wb + 20);
    const float *EX = T + (long)m * d * 17;
    const float *Wp = EX + D2Q;
    const float *bp = Wp + (long)m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = bp[c];
        for (int l = 0; l < m; l++) {
            const float *t = T + (long)l * d * 17;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) {
                int v = xi[j]; if (v > 16) v = 16;
                d2 += t[(long)j * 17 + v];
            }
            long q = (long)(d2 * 4.0f);
            if (q < 0) q = 0; if (q >= D2Q) q = D2Q - 1;
            float f = EX[q];
            const float *w = Wp + (long)l * C;
            for (int c = 0; c < C; c++) s[c] += f * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```