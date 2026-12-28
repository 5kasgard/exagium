```hypothesis
Family: label-rff — random Fourier Feature ridge classifier (Rahimi & Recht 2007), exported as a
two-layer table+cosine model. Train: z-score the 64 ordinal bytes, draw F random cosine directions
(seed 1), solve an exact multi-class ridge (closed form, primal F x F) on the 2867 items. Gamma, F
and lambda are picked on the card's tuning split (last 20% of train.in), then refit on all of train.
Why it should do well: RFF ridge approximates the RBF kernel; kernel ridge is the best family ever
measured here (0.9916) but at 1.6M Ir/item, and a hard-margin RBF point classifier typically lands
near 0.98-0.99 on optdigits — well above label-gbdt's 0.9791. Inference is F dot products of length
64 plus one cosf per feature, so at F=256-512 it should run at ~150-350k Ir/item, far cheaper than
krr. If tuning accuracy stays below 0.979 - 1 SE, the RBF approximation with these budgets is too
lossy and the family fails.
```

```python
"""Random Fourier Feature ridge (label-rff) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: z-scored bytes (card type ordinal), phi_f = sqrt(2/F) * cos(gamma * a_f . z + b_f), a_f ~ N(0,I),
b_f ~ U(0,2pi). Exact multi-class ridge (primal F x F solve, one-hot targets, intercept column).
gamma/F/lambda chosen on the tuning split (last 20% of train.in, file order), cheapest within one
standard error of the best; then refit on all of train.
Weights: int32 magic 0x31534652 ('RFS1'), d, F, C; float32 mu[d], isd[d], b[F], V[d*F] (V[j*F+f] =
gamma*A[j,f]), W[F*C], cw[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED, FMAX = 1, 512
GAMMAS = [0.05, 0.1, 0.2, 0.4]
FS = [128, 256, 512]
LAMS = [0.01, 0.1, 1.0]
MAGIC = 0x31534652


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def solve(P, Y, lam):
    G = P.T @ P
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, P.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    isd = 1.0 / sd
    Z = (X - mu) * isd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    A = rng.standard_normal((d, FMAX))
    b = rng.uniform(0.0, 2.0 * math.pi, FMAX)

    nf = n // 5
    fit, tune = slice(0, n - nf), slice(n - nf, n)
    Yfit = Y[fit]
    results, cosB = {}, {}
    for g in GAMMAS:
        B = Z @ (A * g) + b
        cosB[g] = np.cos(B)
        Pt = cosB[g][tune]
        for F in FS:
            sc = math.sqrt(2.0 / F)
            Pfa = np.hstack([cosB[g][fit][:, :F] * sc, np.ones((n - nf, 1))])
            Pta = np.hstack([Pt[:, :F] * sc, np.ones((nf, 1))])
            for lam in LAMS:
                W = solve(Pfa, Yfit, lam)
                pred = np.argmax(Pta @ W, axis=1)
                results[(g, F, lam)] = float((pred == y[tune]).mean())
    best = max(results.values())
    se = math.sqrt(best * (1.0 - best) / nf) or 1.0
    cands = [k for k, v in results.items() if v >= best - se]
    g, F, lam = min(cands, key=lambda k: (k[1], -results[k]))

    P = np.hstack([cosB[g][:, :F] * math.sqrt(2.0 / F), np.ones((n, 1))])
    W = solve(P, Y, lam)
    Wf = W[:F].astype("<f4")
    cw = W[F].astype("<f4")
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += (A[:, :F] * g).astype("<f4").tobytes()
    out += Wf.tobytes() + cw.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random Fourier Feature ridge (label-rff): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights (see train.py): int32 magic 0x31534652, d, F, C; float32 mu[d], isd[d], b[F],
 * V[d*F] (V[j*F+f]), W[F*C], cw[C]. z_j = (x_j - mu_j)*isd_j; phi_f = cosf(b_f + sum_j V[j*F+f]*z_j)
 * * sqrt(2/F); score_c = cw_c + sum_f phi_f * W[f*C+c]. */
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
    if (nw < 16 || hd[0] != 0x31534652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || F < 1 || F > 65536 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + F + (long)d * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fl = (const float *)(hd + 4);
    const float *mu = fl, *isd = mu + d, *B = isd + d, *V = B + F;
    const float *Wf = V + (long)d * F, *cw = Wf + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d), *acc = malloc(sizeof(float) * F), *s = malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / (float)F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = ((float)xi[j] - mu[j]) * isd[j];
        for (int f = 0; f < F; f++) acc[f] = B[f];
        for (int j = 0; j < d; j++) {
            const float *v = V + (long)j * F;
            float zj = z[j];
            for (int f = 0; f < F; f++) acc[f] += v[f] * zj;
        }
        for (int f = 0; f < F; f++) acc[f] = cosf(acc[f]) * scale;
        for (int c = 0; c < C; c++) s[c] = cw[c];
        for (int f = 0; f < F; f++) {
            float p = acc[f];
            const float *w = Wf + (long)f * C;
            for (int c = 0; c < C; c++) s[c] += p * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```