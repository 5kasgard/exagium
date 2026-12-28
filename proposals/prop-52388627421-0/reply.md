```hypothesis
Family: label-quad — quadratic (second-order) logistic regression on z-scored ordinal bytes, i.e.
score_c = x^T A_c x + w_c·x + b_c, trained full-batch with Adam. The quadratic term captures the
pairwise pixel co-activation structure that optdigits strokes have (curves = correlated pixel pairs),
which the linear table family (0.9613) cannot express; optdigits is small and smooth, so a
regularized quadratic model typically lands near boosted trees. L2 strength is the only setting and
is chosen on the card's tuning split (last 20% of train.in), then retrained on all of train.
Inference is 10 symmetric quadratic forms (2080 MACs per class, ~21k MACs/item), cheaper than
label-gbdt's 41743 Ir/item. Falsifier: dev accuracy ≤ label-linear (0.9613) would show the quadratic
term is only overfitting and the family does not help here.
```

```python
"""label-quad: quadratic logistic regression for label tasks with fixed-size ordinal byte items.
score_c = x^T A_c x + w_c.x + b_c with x z-scored per byte. Full-batch Adam; the single setting L2 is
chosen on the card's tuning split (last 20% of train.in, file order), then the model is retrained on
all of train. Deterministic, single thread, stdlib + numpy only.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x31514454 ('TQD1'), d, C; float32 mu[d], sd[d], b[C], w[C*d],
Apack[C][d*(d+1)/2] (upper triangle incl. diagonal, off-diagonals carry the 2x fold)."""
import json, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

STEPS, LR = 350, 0.02
GRID = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    return (X - mu) / sd, mu.astype(np.float64), sd.astype(np.float64)


def forward(A, w, b, Z):
    n, d = Z.shape
    C = A.shape[0]
    S = np.empty((n, C))
    for c in range(C):
        S[:, c] = np.sum(Z * (Z @ A[c]), axis=1)
    return S + Z @ w.T + b


def fit(Z, y, C, l2, steps=STEPS, lr=LR):
    n, d = Z.shape
    A = np.zeros((C, d, d)); w = np.zeros((C, d)); b = np.zeros(C)
    mA = np.zeros_like(A); vA = np.zeros_like(A)
    mw = np.zeros_like(w); vw = np.zeros_like(w)
    mb = np.zeros(C); vb = np.zeros(C)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        S = forward(A, w, b, Z)
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gA = np.empty_like(A); gw = np.empty_like(w)
        for c in range(C):
            gA[c] = Z.T @ (G[:, c:c + 1] * Z) + l2 * A[c]
            gw[c] = G[:, c] @ Z + l2 * w[c]
        gb = G.sum(axis=0)
        for p, g, m, v in ((A, gA, mA, vA), (w, gw, mw, vw), (b, gb, mb, vb)):
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            p -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return A, w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    ntr = n - n // 5  # last 20% is the tuning split
    Ztr, ytr = X[:ntr], y[:ntr]
    Ztu, ytu = X[ntr:], y[ntr:]

    best_l2, best_acc = GRID[0], -1.0
    for l2 in GRID:
        Zf, _, _ = features(Ztr)
        A, w, b = fit(Zf, ytr, C, l2)
        Zt, _, _ = features(Ztu)
        acc = float((predict(A, w, b, Zt) == ytu).mean())
        if acc > best_acc:
            best_acc, best_l2 = acc, l2

    Z, mu, sd = features(X)
    A, w, b = fit(Z, y, C, best_l2)

    d = X.shape[1]
    iu, ju = np.triu_indices(d)
    B = A + A.transpose(0, 2, 1)
    Ap = B[:, iu, ju].copy()
    Ap[:, iu == ju] *= 0.5
    out = struct.pack("<3i", 0x31514454, d, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += Ap.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


def predict(A, w, b, Z):
    return forward(A, w, b, Z).argmax(axis=1)


if __name__ == "__main__":
    main()
```

```c
/* label-quad inference: ./infer weights.bin in.rec N
 * Each record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x31514454, d, C; float32 mu[d], sd[d], b[C], w[C*d], Apack[C][d*(d+1)/2]
 * (row-major upper triangle j<=k; off-diagonal entries already carry the 2x fold). */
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
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31514454) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d < 1 || d > 4096 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long P = (long)d * (d + 1) / 2;
    if (nw != 12 + 4L * (2L * d + C + (long)C * d + (long)C * P)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + d, *b = sd + d, *w = b + C, *A = w + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            double s = sd[j] != 0.0f ? sd[j] : 1.0f;
            z[j] = ((double)xi[j] - mu[j]) / s;
        }
        unsigned char best = 0; double bestsc = 0.0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            const float *wc = w + (long)c * d, *ac = A + (long)c * P;
            for (int j = 0; j < d; j++) s += (double)wc[j] * z[j];
            long p = 0;
            for (int j = 0; j < d; j++) {
                double zj = z[j];
                for (int k2 = j; k2 < d; k2++) s += (double)ac[p++] * zj * z[k2];
            }
            if (c == 0 || s > bestsc) { bestsc = s; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```