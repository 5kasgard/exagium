```hypothesis
Family: label-rff — Random Fourier Features (Rahimi & Recht 2007) + closed-form ridge regression, table-free
but cheap at inference. z-score the 64 ordinal bytes, sample m random cosine features f_j = cos(w_j·x + b_j)
(w_j ~ N(0, 2γ I)), solve (F'F + λI)A = F'Y exactly. This approximates an RBF-kernel ridge classifier (KRR was
the best-ever on this task at 0.9916 but cost 1.6M Ir/item); RFF keeps most of the kernel's accuracy while
inference is only m dot products of length d plus m cosines — a few tens of thousands of Ir/item at m≤256,
cheaper than label-gbdt's 41743. γ, λ are tuned on the last 20% of train.in (file order); m is chosen on the
same split, preferring the smallest m within tie margin. Failure signature: if tuning accuracy at m=512 stays
below ~0.975 (RFF variance too high for n≈2867), this family does not beat gbdt and should be dropped.
```
```python
"""label-rff: Random Fourier Features + ridge for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Hyperparameters (gamma, lambda, m) chosen on the last 20% of train.in in file order, then refit on all of train.
Weights: int32 magic 0x52464631, d, m, C; float32 mean[d], invsd[d], proj[m][d], bias[m], fmean[m],
A[m][C], ymean[C]. Inference: std = (x-mean)*invsd; f_j = cos(bias_j + proj_j·std) - fmean_j;
scores = A^T f + ymean; argmax (first max wins)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, struct, sys

import numpy as np

MAGIC = 0x52464631
MS = [128, 256, 512]
GAMMAS = [0.015625, 0.03125, 0.0625, 0.125, 0.25, 0.5]
LAMBDAS = [1e-3, 1e-2, 1e-1]
SEED = 1
TIE = 0.001  # prefer smaller m within this tuning-accuracy margin


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(F, Y, lam):
    mu = F.mean(0)
    Fc = F - mu
    A = np.linalg.solve(Fc.T @ Fc + lam * np.eye(F.shape[1]), Fc.T @ Y)
    return A, mu, Y.mean(0)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    mean = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    inv = 1.0 / sd
    Xs = (X - mean) * inv
    nspl = (n * 4) // 5
    itr, itn = np.arange(nspl), np.arange(nspl, n)
    Yall = np.eye(C)[y]
    Ytr, Ytn = Yall[itr], Yall[itn]
    U = rng.normal(size=(max(MS), d))
    B = rng.uniform(0.0, 2.0 * np.pi, size=(max(MS),))
    best = None  # (tune_acc, -m, gamma, lam, m)
    for m in MS:
        Zw = Xs @ U[:m].T
        for g in GAMMAS:
            F = np.cos(np.sqrt(2.0 * g) * Zw + B[:m])
            for lam in LAMBDAS:
                A, fmu, ymu = fit(F[itr], Ytr, lam)
                pred = np.argmax((F[itn] - fmu) @ A + ymu, axis=1)
                acc = float((pred == y[itn]).mean())
                cand = (acc, -m, g, lam, m)
                if best is None or cand[:2] > best[:2]:
                    best = cand
    _, negm, g, lam, m = best
    Zw = Xs @ U[:m].T
    F = np.cos(np.sqrt(2.0 * g) * Zw + B[:m])
    A, fmu, ymu = fit(F, Yall, lam)
    proj = (np.sqrt(2.0 * g) * U[:m]).astype("<f4")
    out = struct.pack("<4i", MAGIC, d, m, C)
    out += mean.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += np.ascontiguousarray(proj).tobytes()
    out += B[:m].astype("<f4").tobytes() + fmu.astype("<f4").tobytes()
    out += np.ascontiguousarray(A.astype(np.float32)).astype("<f4").tobytes()
    out += ymu.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): int32 magic 0x52464631, d, m, C; float32 mean[d], invsd[d],
 * proj[m][d], bias[m], fmean[m], A[m][C], ymean[C]. Output: one byte per item, argmax class. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], m = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || m < 1 || m > 65536 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + 2L * m + (long)m * d + (long)m * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mean = (const float *)(hd + 4), *invsd = mean + d, *proj = invsd + d;
    const float *bias = proj + (long)m * d, *fmean = bias + m, *A = fmean + m, *ymean = A + (long)m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sx = malloc(sizeof(float) * d), *f = malloc(sizeof(float) * m), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) sx[j] = ((float)xi[j] - mean[j]) * invsd[j];
        for (int j = 0; j < m; j++) {
            float dot = bias[j];
            const float *p = proj + (long)j * d;
            for (int t = 0; t < d; t++) dot += p[t] * sx[t];
            f[j] = cosf(dot) - fmean[j];
        }
        for (int c = 0; c < C; c++) {
            float s = ymean[c];
            for (int j = 0; j < m; j++) s += A[(long)j * C + c] * f[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```