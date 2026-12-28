```hypothesis
Family: label-rbf-ridge — kernel ridge regression on an RBF kernel with a small deterministic subset of training digits as centers (Nyström-style). Scores are a weighted sum of Gaussian kernel values against m centers, so inference is O(m*d + m*C) — with m≈256 that is ~50k instructions/item, comparable to label-gbdt. KRR with all training centers already scored 0.9916 on this task, so a well-tuned m-center approximation should land near 0.98–0.99, above label-gbdt's 0.9791; gamma, lambda, and m are chosen on the card's tuning split only. Fail signal: if tuning-split accuracy of the best RBF-ridge fit stays below ~0.975 or the tuned model does not beat 0.9791 on dev, the center budget is too small and the family loses to label-gbdt.
```
```python
"""label-rbf-ridge: kernel ridge regression with RBF kernel over a deterministic subset of training
items as centers. Tuning (m, gamma, lambda) on the last 20% of train.in in file order, then refit on
all of train. Deterministic: no RNG, evenly spaced centers, single thread.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x52424631, d, m, C; float64 gamma; uint8 centers[m][d];
float64 W[(m+1)][C] (last row is the bias). Scores = sum_u k(x,c_u)*W[u] + W[m]."""
import json, os, struct, sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

MS = [192, 256, 320]
GAMMAS = [1.0, 2.0, 4.0, 8.0]
LAMS = [0.01, 0.1, 1.0]
MAGIC = 0x52424631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(Xtr, ytr, C, centers, gamma, lam):
    """Return W of shape (m+1, C) float64 for kernel ridge on RBF features."""
    Xf = Xtr.astype(np.float64) / 16.0
    Cf = centers.astype(np.float64) / 16.0
    d2 = (Xf * Xf).sum(1)[:, None] + (Cf * Cf).sum(1)[None, :] - 2.0 * (Xf @ Cf.T)
    K = np.exp(-gamma * np.maximum(d2, 0.0))
    K1 = np.concatenate([K, np.ones((K.shape[0], 1))], axis=1)
    Y = np.zeros((len(ytr), C), np.float64)
    Y[np.arange(len(ytr)), ytr] = 1.0
    A = K1.T @ K1
    A[np.arange(A.shape[0]), np.arange(A.shape[0])] += lam
    return np.linalg.solve(A, K1.T @ Y)


def pick_centers(X, m):
    idx = (np.arange(m) * (len(X) / m)).astype(np.int64)
    return X[idx]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)[:, :d]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)

    n_val = max(1, n // 5)
    Xt, yt = X[:n - n_val], y[:n - n_val]
    Xv, yv = X[n - n_val:], y[n - n_val:]

    best = None
    for m in MS:
        m_t = min(m, len(yt))
        ctr = pick_centers(Xt, m_t)
        for g in GAMMAS:
            for lam in LAMS:
                W = fit(Xt, yt, C, ctr, g, lam)
                Xf = Xv.astype(np.float64) / 16.0
                Cf = ctr.astype(np.float64) / 16.0
                dv = (Xf * Xf).sum(1)[:, None] + (Cf * Cf).sum(1)[None, :] - 2.0 * (Xf @ Cf.T)
                Kv = np.concatenate([np.exp(-g * np.maximum(dv, 0.0)),
                                     np.ones((len(Xv), 1))], axis=1)
                acc = float((Kv @ W).argmax(1).__eq__(yv).mean())
                if best is None or acc > best[0]:
                    best = (acc, m, g, lam)
    _, m, g, lam = best

    m = min(m, n)
    centers = pick_centers(X, m)
    W = fit(X, y, C, centers, g, lam)
    out = struct.pack("<4i", MAGIC, d, m, C) + struct.pack("<d", g)
    out += centers.astype(np.uint8).tobytes()
    out += np.ascontiguousarray(W, dtype="<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf-ridge inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52424631, d, m, C; float64 gamma; uint8 centers[m][d];
 * float64 W[(m+1)][C] (last row = bias). Output: one byte per record, the argmax class. */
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
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, m, C;
    memcpy(&d, wb + 4, 4); memcpy(&m, wb + 8, 4); memcpy(&C, wb + 12, 4);
    double gamma;
    memcpy(&gamma, wb + 16, 8);
    if (d < 1 || m < 1 || C < 1 || C > 256 ||
        nw != 20L + (long)m * d + 8L * ((long)m + 1) * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *ctr = wb + 20;
    const double *W = (const double *)(ctr + (long)m * d);
    const double *Wb = W + (long)m * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *acc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = Wb[c];
        for (int u = 0; u < m; u++) {
            const unsigned char *cu = ctr + (long)u * d;
            double d2 = 0.0;
            for (int j = 0; j < d; j++) {
                double diff = (double)xi[j] - (double)cu[j];
                d2 += diff * diff;
            }
            double kv = exp(-gamma * d2 / 256.0);
            const double *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) acc[c] += kv * wu[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```