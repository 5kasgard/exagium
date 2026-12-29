```hypothesis
Family: nystrom-krr — kernel ridge regression with a Gaussian kernel, made cheap by Nyström
approximation: only M=128 landmark points (deterministic random subset of train) are stored, so
inference is M kernel evaluations (64-dim RBF) + an (M+1)xC linear readout, ~30k Ir/item, well
under label-gbdt's 41743, while exact KRR is the best known accuracy on this task (0.9916) and
even noisy Nyström KRR should land near 0.985-0.99 on optdigits, where RBF kernels are strong.
Hyperparameters (sigma over 6 values, lambda over 5) are chosen on the tuning split (last 20% of
train.in, file order) with a deterministic grid, then refit on all of train; training is an exact
(M+1)x(M+1) ridge solve, deterministic and fast. Failure mode: if Nyström with 128 landmarks
cannot reach ~0.98 on the tuning split at any sigma, the approximation is too coarse and the
family should be dropped; if dev accuracy is below 0.9791 the claim is refuted.
```
```python
"""nystrom-krr: Gaussian-kernel ridge regression, Nyström-approximated with M landmarks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Hyperparameters (sigma, lambda) are picked on the tuning split (last 20% of train.in, file order),
then the model is refit on all of train. Weights: int32 magic 0x3153524B, d, M, C; float32
sigma2inv (1/(2*sigma^2)); M*d bytes of landmark uint8 points; float32 A[(M+1)*C] row-major
(M kernel weights then 1 bias row, per class)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys
import numpy as np

SEED, M, C_MAX = 1, 128, 10
SIGMAS = [0.15, 0.25, 0.4, 0.6, 0.9, 1.3]   # on pixels scaled to [0,1]
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
MAGIC = 0x3153524B


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kernel(A_u8, B_u8, s2inv, chunk=64):
    """RBF kernel between uint8 point sets, rows of A vs rows of B (float64)."""
    A = A_u8.astype(np.float64) / 16.0
    out = np.empty((A_u8.shape[0], B_u8.shape[0]))
    Bs = B_u8.astype(np.float64) / 16.0
    Bsq = (Bs * Bs).sum(1)
    for s in range(0, A.shape[0], chunk):
        e = min(s + chunk, A.shape[0])
        As = A[s:e]
        d2 = (As * As).sum(1)[:, None] + Bsq[None, :] - 2.0 * (As @ Bs.T)
        np.maximum(d2, 0.0, out=d2)
        out[s:e] = np.exp(-d2 * s2inv)
    return out


def fit(Ktl, y, lam, C):
    """Ridge on feature map phi(x) = [k(x, landmarks), 1]. Ktl: (M, n_train_in_subset)."""
    n = Ktl.shape[1]
    Phi = np.vstack([Ktl, np.ones((1, n))])
    G = Phi @ Phi.T
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    G[np.diag_indices_from(G)] += lam * n
    A = np.linalg.solve(G, Phi @ Y)          # (M+1, C)
    return A


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = min(card["classes"], C_MAX)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    ntune = n - (4 * n) // 5                  # last 20% in file order
    ntr, nva = n - ntune, ntune
    rng = np.random.default_rng(SEED)
    lm = X[rng.permutation(n)[:M]].copy()     # landmarks (subset regression)

    K_tr_lm = kernel(lm, X[:ntr], 1.0).T      # (M, ntr) placeholder; sigma applied later
    # recompute properly per sigma: distances first, then scale
    def kern_sigma(Xa_u8, Xb_u8, sigma):
        s2inv = 1.0 / (2.0 * sigma * sigma)
        return kernel(Xa_u8, Xb_u8, s2inv)

    best, best_acc = None, -1.0
    for sigma in SIGMAS:
        Ktl_tr = kern_sigma(lm, X[:ntr], sigma).T   # (M, ntr)
        Ktl_va = kern_sigma(lm, X[ntr:], sigma).T   # (M, nva)
        for lam in LAMBDAS:
            A = fit(Ktl_tr, y[:ntr], lam, C)
            S = np.vstack([Ktl_va, np.ones((1, nva))]).T @ A
            acc = float((S.argmax(1) == y[ntr:]).mean())
            if acc > best_acc:
                best_acc, best = (sigma, lam), acc
    sigma, lam = best

    Ktl_all = kern_sigma(lm, X, sigma).T      # (M, n)
    A = fit(Ktl_all, y, lam, C).astype(np.float32)
    A = np.ascontiguousarray(A)

    out = struct.pack("<4i", MAGIC, d, M, C)
    out += struct.pack("<f", np.float32(1.0 / (2.0 * sigma * sigma)))
    out += lm.astype(np.uint8).tobytes()
    out += A.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* nystrom-krr inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x3153524B, d, M, C; float32 s2inv; M*d uint8 landmarks;
 * float32 A[(M+1)*C] (M kernel rows then 1 bias row, per class). Output: one byte per item. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(w, "KRS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, M, C;
    memcpy(&d, w + 4, 4); memcpy(&M, w + 8, 4); memcpy(&C, w + 12, 4);
    float s2inv;
    memcpy(&s2inv, w + 16, 4);
    if (d < 1 || d > 65536 || M < 1 || M > 65536 || C < 1 || C > 256 || s2inv <= 0.0f ||
        nw != 20L + (long)M * d + 4L * (M + 1) * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *lm = w + 20;
    const float *A = (const float *)(lm + (long)M * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * (M + 1));
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            const unsigned char *L = lm + (long)m * d;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float t = (float)xi[j] - (float)L[j];
                d2 += t * t;
            }
            phi[m] = expf(-d2 * s2inv);
        }
        phi[M] = 1.0f;
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int m = 0; m <= M; m++) {
            float p = phi[m];
            const float *ar = A + (long)m * C;
            for (int c = 0; c < C; c++) s[c] += p * ar[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```