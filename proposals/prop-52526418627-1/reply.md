```hypothesis
Family: label-krr — kernel ridge classification with an RBF kernel over the 64 raw pixel counts (dual weights over a deterministic subset of ~256-512 training prototypes, plus a bias term; hyperparameters gamma, lambda, P tuned only on the tuning split, then refit on all of train).
Why it should do well: optdigits classes are near-convex clusters in pixel-count space; an RBF kernel ridge solution is close to the Bayes-optimal smooth boundary for such data and typically outperforms boosted trees on this dataset (~0.98-0.99). Inference is one expf per prototype plus a P*C dot product; with a per-byte squared-distance table (sum of 64 table lookups, one expf) it should cost ~35-40k Ir/item, at or below label-gbdt's 41743, with higher accuracy. It is also a genuinely different family (kernel/dual method, no trees, no backprop).
What would show it does not: dev accuracy at or below label-gbdt's 0.9791, or matching accuracy only at higher Ir/item; also failure of the reproduce gate would invalidate it.
```
```python
"""label-krr: kernel ridge classification, RBF kernel, for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG: prototype
subset is a deterministic stride over file order). Hyperparameters (P, gamma, lambda) are chosen on
the card's tuning split (last 20% of train.in in file order), then the model is refit on all of train.
Weights: int32 magic 0x4B525231, P, C, 0; float32 gamma; P*64 uint8 prototypes; P*C float32 dual
weights (rows) whose last... no bias row: bias is the extra row appended to A and stored last."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, struct, sys

import numpy as np

MAGIC = 0x4B525231
PS = [256, 384, 512]
GAMMAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
LAMS = [1e-4, 1e-3, 1e-2, 1e-1]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def proto_idx(m, P):
    if m <= P:
        return np.arange(m)
    return np.unique(np.round(np.linspace(0, m - 1, P)).astype(np.int64))


def fit(Xf, y, C, P, gamma, lam):
    idx = proto_idx(len(Xf), P)
    Xp = Xf[idx]
    d2 = ((Xf * Xf).sum(1)[:, None] + (Xp * Xp).sum(1)[None, :] - 2.0 * (Xf @ Xp.T))
    K = np.exp(-gamma * np.maximum(d2, 0.0))
    Kb = np.concatenate([K, np.ones((len(K), 1), np.float32)], axis=1)
    Y = np.zeros((len(y), C), np.float32)
    Y[np.arange(len(y)), y] = 1.0
    M = Kb.T @ Kb + lam * np.eye(Kb.shape[1], dtype=np.float32)
    A = np.linalg.solve(M, Kb.T @ Y)
    return Xp.astype(np.uint8), A.astype(np.float32)


def predict(Xf, Xp, A, gamma):
    Xpf = Xp.astype(np.float32)
    d2 = ((Xf * Xf).sum(1)[:, None] + (Xpf * Xpf).sum(1)[None, :] - 2.0 * (Xf @ Xpf.T))
    K = np.exp(-gamma * np.maximum(d2, 0.0))
    s = K @ A[:-1] + A[-1]
    return np.argmax(s, axis=1)  # first max wins, ties -> smallest class


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = X.astype(np.float32)
    n = len(Xf)
    n1 = n - n // 5  # tuning split = last 20% in file order
    Xt, Xv, yt, yv = Xf[:n1], Xf[n1:], y[:n1], y[n1:]

    best = None  # (acc, P, gamma, lam); strictly-better acc only => ties keep smaller P/gamma/lam
    for P in PS:
        for gamma in GAMMAS:
            for lam in LAMS:
                Xp, A = fit(Xt, yt, C, P, gamma, lam)
                acc = float((predict(Xv, Xp, A, gamma) == yv).mean())
                if best is None or acc > best[0]:
                    best = (acc, P, gamma, lam)
    _, P, gamma, lam = best

    Xp, A = fit(Xf, y, C, P, gamma, lam)
    P = len(Xp)
    out = struct.pack("<4i", MAGIC, P, C, 0) + struct.pack("<f", gamma)
    out += Xp.tobytes() + A.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-krr: RBF kernel ridge classifier. ./infer weights.bin in.rec N
 * Weights (see train.py): int32 magic 0x4B525231, P, C, 0; float32 gamma;
 * P*64 uint8 prototypes; P*C float32 dual weights (class-major rows); last row is the bias.
 * Per item, per prototype: S = sum_j T[p][j][x_j] where T[p][j][v] = -gamma*(p_j - v)^2
 * (tables built once at startup), e = expf(S), score_c += A[p*C+c]*e. First max wins. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "KRR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t P, C, zero;
    memcpy(&P, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&zero, wb + 12, 4);
    float gamma;
    memcpy(&gamma, wb + 16, 4);
    if (P < 1 || P > 1000000 || C < 1 || C > 256 || zero != 0 || !isfinite(gamma) || gamma < 0.0f) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw != 20L + (long)P * 64 + (long)P * C * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *Xp = wb + 20;
    const float *A = (const float *)(wb + 20 + (long)P * 64);

    /* per-prototype, per-byte table of -gamma*(p_j - v)^2 for v = 0..255 */
    float *T = malloc((size_t)P * 64 * 256 * sizeof(float));
    if (!T) { fprintf(stderr, "oom\n"); return 3; }
    for (int32_t p = 0; p < P; p++)
        for (int j = 0; j < 64; j++) {
            float pj = (float)Xp[(long)p * 64 + j];
            float *t = T + ((long)p * 64 + j) * 256;
            for (int v = 0; v < 256; v++) {
                float dv = (float)v - pj;
                t[v] = -gamma * dv * dv;
            }
        }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    if (!sc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int c = 0; c < C; c++) sc[c] = 0.0f;
        for (int32_t p = 0; p < P; p++) {
            float S = 0.0f;
            const float *tp = T + (long)p * 64 * 256;
            for (int j = 0; j < 64; j++) S += tp[((long)j << 8) | xi[j]];
            float e = expf(S);
            const float *ap = A + (long)p * C;
            for (int c = 0; c < C; c++) sc[c] += ap[c] * e;
        }
        const float *bias = A + (long)P * C;
        unsigned char best = 0;
        float bs = sc[0] + bias[0];
        for (int c = 1; c < C; c++) {
            float s = sc[c] + bias[c];
            if (s > bs) { bs = s; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```