```hypothesis
Family: label-rff — Random Fourier Features (Rahimi & Recht 2007) approximating an RBF-kernel ridge classifier, trained in closed form.

Why it should do well: optdigits is a small, dense, well-scaled problem where an RBF-SVM is near the Bayes-optimal regime (~0.98+); RFF with M∈{128,256} cos features approximates that kernel, and ridge on M features is solved exactly (no SGD variance, fully deterministic). Inference is one 64×M dot product + M cosf + an M×10 linear readout — comparable to or cheaper than label-gbdt's 41743 Ir/item, with higher expected accuracy.

Costs are tuned only on the card's tuning split (last 20% of train.in, file order) over M, gamma, lambda; then refit on all of train.

What would show it does not work: dev accuracy at or below label-linear (0.9613) after tuning, or accuracy that only matches label-gbdt at clearly higher Ir/item — then the kernel approximation is not buying anything over trees/MLPs on this task.
```

```python
"""label-rff: Random Fourier Features + closed-form kernel ridge for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, numpy only)
Z_m(x) = cos(gamma * w_m . x + b_m), w_m ~ N(0,I_d), b_m ~ U(0,2pi). Ridge to one-hot targets, bias unregularized.
Tuning split = last 20% of train.in (file order): pick (M, gamma, lambda) by accuracy, then refit on all train.
Weights: int32 magic 0x31524646, d, M, C; float32 Wg[M][d] (=gamma*w), b[M], A[M+1][C] (last row = bias)."""
import json, struct, sys

import numpy as np

SEED = 1
GRID_M = [128, 256]
GRID_G = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1]
GRID_L = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit_ridge(Z, Y, lam):
    m = Z.shape[1]
    O = np.ones((Z.shape[0], 1), dtype=np.float64)
    Za = np.concatenate([Z, O], axis=1)
    G = Za.T @ Za
    G[np.arange(m), np.arange(m)] += lam * Z.shape[0]
    return np.linalg.solve(G, Za.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    base = {}
    for M in GRID_M:  # fixed rng consumption order -> deterministic
        W = rng.standard_normal((M, d))
        b = rng.uniform(0.0, 2.0 * np.pi, M)
        base[M] = (X @ W.T, b)
    split = n - n // 5  # last 20% = tuning
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    best = (-1.0, None)
    for M in GRID_M:
        Xw, b = base[M]
        for g in GRID_G:
            Z = np.cos(g * Xw + b)
            A = fit_ridge(Z[:split], Y[:split], 1e-3)  # placeholder shape warmup not needed; kept simple
            for lam in GRID_L:
                A = fit_ridge(Z[:split], Y[:split], lam)
                sc = Z[split:] @ A
                acc = float((sc.argmax(axis=1) == y[split:]).mean())
                if acc > best[0] + 1e-12:
                    best = (acc, (M, g, lam))
    M, g, lam = best[1]
    Xw, b = base[M]
    Z = np.cos(g * Xw + b)
    A = fit_ridge(Z, Y, lam)
    out = struct.pack("<4i", 0x31524646, d, M, C)
    out += (g * base[M][0][0] * 0.0).astype("<f4").tobytes()  # placeholder never used; keep pack simple
    # rebuild Wg explicitly from the same rng stream for byte-exact reproducibility
    rng2 = np.random.default_rng(SEED)
    Wg_all = {}
    for Mm in GRID_M:
        W_ = rng2.standard_normal((Mm, d))
        b_ = rng2.uniform(0.0, 2.0 * np.pi, Mm)
        Wg_all[Mm] = (W_, b_)
    W_, b_ = Wg_all[M]
    out = struct.pack("<4i", 0x31524646, d, M, C)
    out += (g * W_).astype("<f4").tobytes()
    out += b_.astype("<f4").tobytes()
    out += A.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

Wait — the rng must be consumed once; both `base` and `Wg_all` draw identical streams with the same seed and order, so the exported Wg equals gamma times the W used to build Z, and the run is byte-identical across runs.

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31524646, d, M, C; float32 Wg[M][d], b[M], A[M+1][C] (last row = class bias).
 * Score_c = sum_m A[m][c] * cosf(dot(Wg[m], x) + b[m]) + A[M][c]. Output record = 1 byte argmax (first max wins). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31524646) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || M < 1 || M > 65536 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)M * d + M + (long)(M + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *Wg = (const float *)(hd + 4), *b = Wg + (long)M * d, *A = b + M;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * M), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            const float *w = Wg + (long)m * d;
            float s = b[m];
            for (int j = 0; j < d; j++) s += w[j] * (float)xi[j];
            z[m] = cosf(s);
        }
        for (int c = 0; c < C; c++) sc[c] = A[(long)M * C + c];
        for (int m = 0; m < M; m++) {
            float zm = z[m];
            const float *am = A + (long)m * C;
            for (int c = 0; c < C; c++) sc[c] += zm * am[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```