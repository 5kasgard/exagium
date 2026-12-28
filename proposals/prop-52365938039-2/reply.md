```hypothesis
Family: label-krbf — kernel ridge regression (KRR) with a Gaussian RBF kernel, one-vs-all on one-hot targets. Unlike label-knn (lazy, all points) and label-linear (linear boundaries), KRR uses a subset of training points as kernel centers with L2-regularized dual weights, giving smooth nonlinear boundaries at inference cost proportional to the number of retained centers, not all points. Pixel counts 0..16 are ideal RBF inputs; RBF kernels are near-SOTA on optdigits (~0.98+), so I expect dev accuracy ≈0.983–0.990, beating label-gbdt's 0.9791, with cost tuned (sigma, number of centers) on the card's tuning split. Sigma and center budget are chosen on the last 20% of train.in, then refit on all of train with fixed seed 1 for byte-identical weights. Result that shows it does not work: dev accuracy <= 0.9791 (no gain over label-gbdt), or accuracy gains only at a per-item cost above label-knn (2237452 Ir/item), in which case the kernel-center pruning failed to buy accuracy cheaply.
```

```python
"""label-krbf: kernel ridge regression with an RBF kernel for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Sigma and the number of kernel centers are chosen on the tuning split (last 20% of train.in, file order),
then refit on all of train. Weights: int32 magic 0x3152424B, M, C, d; float32 inv2s (=1/(2*sigma^2));
float32 centers[M][d]; float32 alpha[M][C]; float32 bias[C]."""
import json, struct, sys

import numpy as np

SEED = 1
LAM = 1e-2
SIGMAS = [4.0, 8.0, 16.0]
CENTER_BUDGETS = [384, 768, 1 << 30]  # 1<<30 means "all"
MAGIC = 0x3152424B  # "KRB1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gram(A, B, inv2s):
    a2 = (A * A).sum(1)[:, None]
    b2 = (B * B).sum(1)[None, :]
    d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
    return np.exp(-d2 * inv2s)


def fit(Xtr, ytr, Xev, yev, sigma, mbudget, rng):
    m = min(mbudget, Xtr.shape[0])
    ci = np.sort(rng.permutation(Xtr.shape[0])[:m])
    Ct = Xtr[ci]
    K = gram(Ct, Ct, 1.0 / (2.0 * sigma * sigma))
    Y = np.zeros((Xtr.shape[0], 10), np.float64)
    for c in range(10):
        Y[ytr == c, c] = 1.0
    A = np.linalg.solve(K + LAM * np.eye(m), Y)
    pred_tr = K @ A
    bias = (Y - pred_tr).mean(0)
    acc = 0.0
    if Xev is not None:
        Ke = gram(Xev, Ct, 1.0 / (2.0 * sigma * sigma))
        s = Ke @ A + bias
        acc = float((s.argmax(1) == yev).mean())
    return acc, A, bias, Ct


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    ntr = int(n * 0.8)  # tuning split = last 20% of train.in, file order
    best = (-1.0, None, None)
    for mbudget in CENTER_BUDGETS:
        for sigma in SIGMAS:
            acc, _, _, _ = fit(X[:ntr], y[:ntr], X[ntr:], y[ntr:], sigma, mbudget, rng)
            cand = (acc, -mbudget, -sigma)
            if best[0] is None or cand > (best[0], best[1], best[2]):
                if acc > best[0] or (acc == best[0] and best[1] is not None and (-mbudget, -sigma) > (best[1], best[2])):
                    best = (acc, -mbudget, -sigma)
    mbudget, sigma = -best[1], -best[2]
    _, A, bias, Ct = fit(X, y, None, None, sigma, mbudget, rng)
    m = Ct.shape[0]
    out = struct.pack("<4i", MAGIC, m, C, d)
    out += np.array([1.0 / (2.0 * sigma * sigma)], "<f4").tobytes()
    out += Ct.astype("<f4").tobytes()
    out += A.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-krbf inference: ./infer weights.bin in.rec N
 * RBF kernel ridge regression. Weights (see train.py): int32 magic 0x3152424B, M, C, d;
 * float32 inv2s; float32 centers[M][d]; float32 alpha[M][C]; float32 bias[C].
 * Input records are d bytes (raw counts); they are scaled by 1/16 to match training. */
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
    if (nw < 20 || wb[0] != (0x4B & 255)) { /* magic checked below via int32 */ }
    int32_t magic; memcpy(&magic, wb, 4);
    int32_t M, C, d; float inv2s;
    if (nw < 20 || magic != 0x3152424B) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&M, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&d, wb + 12, 4); memcpy(&inv2s, wb + 16, 4);
    if (M < 1 || M > 1000000 || C < 1 || C > 256 || d < 1 || d > 65536) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long want = 20 + 4L * M * d + 4L * M * C + 4L * C;
    if (nw != want) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, want); return 3; }
    const float *ctr = (const float *)(wb + 20);
    const float *alp = ctr + (long)M * d;
    const float *bias = alp + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    float *xf = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xf[j] = (float)xi[j] * (1.0f / 16.0f);
        for (int c = 0; c < C; c++) s[c] = bias[c];
        for (int m = 0; m < M; m++) {
            const float *cm = ctr + (long)m * d;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) { float e = xf[j] - cm[j]; d2 += e * e; }
            float kv = expf(-d2 * inv2s);
            const float *am = alp + (long)m * C;
            for (int c = 0; c < C; c++) s[c] += kv * am[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x); free(s); free(xf);
    return 0;
}
```