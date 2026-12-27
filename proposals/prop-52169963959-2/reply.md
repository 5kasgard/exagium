```hypothesis
Family: label-lda — shrinkage regularized Linear Discriminant Analysis (Gaussian classifier with a single pooled covariance, exported as C linear scorers).
Why: with a shared covariance the per-class discriminant is exactly linear in x, so inference is one 64x10 dot product (~a few thousand instructions, far below label-gbdt's 41k and label-mlp16's 8.7k). Optdigits classes are compact, roughly Gaussian pixel-count clouds with strong shared correlation structure, so full-covariance LDA (with shrinkage toward the diagonal + ridge for the 2867-sample regime) should land near 0.96-0.98, i.e. match label-linear/label-mlp16 accuracy at a fraction of the cost. The shrinkage alpha is chosen on the card's tuning split only, then refit on all of train.
Falsification: if tuning-split accuracy of the best alpha stays below ~0.96 (well under label-linear), the Gaussian/shared-covariance assumption is too wrong here and the family fails its goal.
```
```python
"""label-lda: shrinkage linear discriminant analysis for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single process)
Model: class means mu_c, pooled within-class covariance S, shrunk S' = (1-a)S + a*diag(S) + ridge*I.
Discriminant delta_c(x) = W_c . x + b_c with W = S'^-1 mu_c, b_c = -0.5 mu_c' S'^-1 mu_c + log pi_c
(quadratic term is class-independent and drops out). Alpha chosen on the tuning split (last 20% of
train.in, file order), then refit on all of train.
Weights: int32 magic 0x4C444131, d, C; float32 W[C][d], b[C]. Inference is C dot products of length d."""
import json, struct, sys

import numpy as np

MAGIC = 0x4C444131
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
RIDGE = 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(X, y, C, alpha):
    n, d = X.shape
    Xf = X.astype(np.float64)
    means = np.zeros((C, d))
    priors = np.zeros(C)
    for c in range(C):
        m = y == c
        priors[c] = m.sum()
        means[c] = Xf[m].mean(axis=0)
    priors = priors / n
    S = np.zeros((d, d))
    for c in range(C):
        Dc = Xf[y == c] - means[c]
        S += Dc.T @ Dc
    S /= (n - C)
    S = (1.0 - alpha) * S + alpha * np.diag(np.diag(S)) + RIDGE * np.trace(S) / d * np.eye(d)
    A = np.linalg.solve(S, means.T)          # d x C
    W = A.T                                   # C x d
    b = -0.5 * np.einsum("cd,dc->c", means, A) + np.log(priors)
    return W.astype(np.float64), b.astype(np.float64)


def predict(X, W, b):
    return np.argmax(X.astype(np.float64) @ W.T + b, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    n_tune = n - (4 * n) // 5  # last 20% in file order is the tuning split
    Xtr, ytr, Xtu, ytu = X[:n - n_tune], y[:n - n_tune], X[n - n_tune:], y[n - n_tune:]
    best_a, best_acc = ALPHAS[0], -1.0
    for a in ALPHAS:
        W, b = fit(Xtr, ytr, C, a)
        acc = float((predict(Xtu, W, b) == ytu).mean())
        if acc > best_acc:
            best_a, best_acc = a, acc
    W, b = fit(X, y, C, best_a)
    out = struct.pack("<3i", MAGIC, d, C)
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lda: shrinkage LDA scorer. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x4C444131, d, C; float64 W[C][d], b[C].
 * Score_c = sum_j W[c][j]*x[j] + b[c]; output argmax class (first max wins), one byte per record. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x41 || wb[2] != 0x44 || wb[3] != 0x4C) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, C;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (d < 1 || C < 1 || C > 256 || nw != 12L + 8L * ((long)C * d + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *W = (const double *)(wb + 12);
    const double *b = W + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            const double *w = W + (long)c * d;
            double acc = b[c];
            for (int j = 0; j < d; j++) acc += w[j] * (double)xi[j];
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```