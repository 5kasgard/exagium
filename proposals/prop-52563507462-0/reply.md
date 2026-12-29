```hypothesis
Family: label-quad — one-vs-rest ridge regression on explicit degree-2 polynomial features
(all 64 linear pixel terms + all 2080 pairwise products/squares, standardized, closed-form solve).
Why: optdigits classes are near quadratically separable in pixel-count space (degree-2 polynomial
SVMs historically reach ~0.98 on this dataset), and the solution is a single weighted feature sum,
so inference is a fixed ~21k multiply-adds — no branching tree walk — likely beating label-gbdt's
accuracy at comparable or lower instructions/item, and strictly deterministic (no seeds needed).
Hyperparameter (L2 strength) chosen only on the last 20% of train.in, then refit on all of train.
Falsification: if dev accuracy <= 0.9791 (label-gbdt) or the tuned model does not beat label-linear's
0.9613 by a clear margin, the quadratic feature map adds nothing here and the family fails.
```
```python
"""label-quad: one-vs-rest ridge regression on explicit degree-2 polynomial features for label
tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features: d raw byte values + all d(d+1)/2 products x_i*x_j (i<=j), standardized to zero mean/unit
variance over the training rows used for the fit, plus a bias term. Weights by a single closed-form
ridge solve (no iterations). The L2 strength is chosen on the tuning split (last 20% of train.in in
file order), then the model is refit on all of train. Weights are folded so inference is just
score_c = sum_m A[m][c] * phi_m(x) + c0[c] with float32 tables.
weights.bin format: int32 magic 0x514C5231, d, C, M; float32 A[M][C]; float32 c0[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x514C5231
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_design(X):
    n, d = X.shape
    M = d + d * (d + 1) // 2
    Phi = np.empty((n, M), dtype=np.float64)
    Phi[:, :d] = X
    Xd = X.astype(np.float64)
    t = d
    for i in range(d):
        for j in range(i, d):
            Phi[:, t] = Xd[:, i] * Xd[:, j]
            t += 1
    return Phi


def fit(Phi, Y, lam):
    Z = np.concatenate([Phi, np.ones((Phi.shape[0], 1))], axis=1)
    R = lam * np.eye(Z.shape[1])
    R[-1, -1] = 0.0
    return np.linalg.solve(Z.T @ Z + R, Z.T @ Y)


def fold(W, mu, sd):
    """Return (A, c0) so scores match (Phi-mu)/sd @ W[:-1] + W[-1]."""
    A = W[:-1] / sd[:, None]
    c0 = W[-1] - ((mu / sd)[:, None] * W[:-1]).sum(axis=0)
    return A, c0


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Phi = poly_design(X)
    M = Phi.shape[1]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0

    split = (n * 4) // 5  # tuning split: last 20% in file order
    tr, tu = Phi[:split], Phi[split:]
    ytr, ytu = y[:split], y[split:]
    mu, sd = tr.mean(0), tr.std(0)
    sd[sd == 0.0] = 1.0
    Ztr, Ztu = (tr - mu) / sd, (tu - mu) / sd
    Ytr = np.zeros((split, C))
    Ytr[np.arange(split), ytr] = 1.0

    best_lam, best_acc = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        W = fit(Ztr, Ytr, lam)
        s = Ztu @ W[:-1] + W[-1]
        acc = float((s.argmax(1) == ytu).mean())
        if acc > best_acc:
            best_lam, best_acc = lam, acc

    mu, sd = Phi.mean(0), Phi.std(0)
    sd[sd == 0.0] = 1.0
    Z = (Phi - mu) / sd
    W = fit(Z, Y, best_lam)
    A, c0 = fold(W, mu, sd)

    out = struct.pack("<4i", MAGIC, d, C, M)
    out += A.astype("<f4").tobytes() + c0.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-quad inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Features: d raw values + all d(d+1)/2 products x_i*x_j (i<=j), matching train.py.
 * weights.bin: int32 magic 0x514C5231, d, C, M; float32 A[M][C]; float32 c0[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x514C5231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], M = hd[3];
    if (d < 1 || C < 1 || C > 256 || M != d + (long)d * (d + 1) / 2 ||
        nw != 16 + 4L * ((long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *A = (const float *)(hd + 4), *c0 = A + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *phi = malloc(sizeof(double) * M);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) phi[j] = xi[j];
        long t = d;
        for (int a = 0; a < d; a++)
            for (int b = a; b < d; b++, t++) phi[t] = (double)xi[a] * xi[b];
        for (int c = 0; c < C; c++) s[c] = c0[c];
        const float *Am = A;
        for (long m = 0; m < M; m++, Am += C) {
            double v = phi[m];
            if (v == 0.0) continue;
            for (int c = 0; c < C; c++) s[c] += v * Am[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        putchar(best);
    }
    return 0;
}
```