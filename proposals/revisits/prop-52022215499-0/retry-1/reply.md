```hypothesis
Family: label-rff — ReLU random Fourier features (arc-cosine kernel features, Cho & Saul 2009) with a closed-form multi-class ridge head. Unlike label-gbdt (axis-aligned trees) or label-linear (per-byte table sum), it builds a nonlinear kernel-space classifier: 64 standardized pixels are projected with D seeded random weights, passed through ReLU, and ridge-solved in closed form (deterministic, no SGD). Optdigits digits are smooth nonlinearly-separable blobs, and kernel ridge on this data typically reaches tree-level accuracy; ReLU features make inference D x 64 MACs (~33-65k), so at D=512 it should match label-gbdt's 0.979 at lower cost, and its errors should differ from trees (complementarity). Failure signature: if tuning-split accuracy of the best (D, s, lambda) does not beat the tuning-split linear baseline, the feature map is not helping and the family should be dropped.
```

```python
"""label-rff: ReLU random Fourier features + closed-form multi-class ridge for label tasks
with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features: z-scored pixels -> D seeded random Gaussian projections scaled by s/sqrt(d),
plus a bias per feature, passed through ReLU, plus a constant-1 column.
Head: multi-class ridge, W = (Phi^T Phi + lam I)^-1 Phi^T Y (closed form, deterministic).
Hyperparameters (D, s, lam) chosen on the card's tuning split (last 20% of train.in, file
order, stats fit on the tuning-train part only), then refit on all of train.
Weights: int32 magic 0x31524652, d, D, C; float32 mu[d], sd[d], Omega[D*d] (row-major),
b[D], W[(D+1)*C] (D feature rows then a bias row)."""
import json, math, os, struct, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

SEED = 1
D_GRID = [512, 1024]
S_GRID = [0.25, 0.5, 1.0, 2.0]
LAM_GRID = [0.01, 0.1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def phi_of(Xn, D, omega, b):
    n = Xn.shape[0]
    h = np.maximum(Xn @ omega.T + b[None, :], 0.0)
    return np.concatenate([h, np.ones((n, 1))], axis=1)


def ridge_fit(phi, Y, lam):
    A = phi.T @ phi + lam * np.eye(phi.shape[1])
    return np.linalg.solve(A, phi.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # ---- tuning split: last 20% of train.in in file order ----
    n_tr = n - n // 5
    mu_tr, sd_tr = standardize(X[:n_tr])
    Xtr = (X[:n_tr] - mu_tr) / sd_tr
    Xtu = (X[n_tr:] - mu_tr) / sd_tr
    Ytr = np.zeros((n_tr, C)); Ytr[np.arange(n_tr), y[:n_tr]] = 1.0
    Ytu = np.zeros((n - n_tr, C)); Ytu[np.arange(n - n_tr), y[n_tr:]] = 1.0

    best = None  # (acc, -D, s_idx, lam_idx) with acc ties broken toward smaller D, s, lam
    for D in D_GRID:
        for si, s in enumerate(S_GRID):
            rng = np.random.default_rng(SEED * 1000003 + D * 97 + si)
            omega = rng.standard_normal((D, d)) * (s / math.sqrt(d))
            b = rng.uniform(0.0, 2.0 * math.pi, D)
            phi_tr = phi_of(Xtr, D, omega, b)
            phi_tu = phi_of(Xtu, D, omega, b)
            for li, lam in enumerate(LAM_GRID):
                W = ridge_fit(phi_tr, Ytr, lam)
                pred = np.argmax(phi_tu @ W, axis=1)
                acc = float((pred == y[n_tr:]).mean())
                key = (acc, -D, -si, -li)
                if best is None or key > best[0]:
                    best = (key, D, s, lam, omega, b)
    _, D, s, lam, omega, b = best

    # ---- final fit on all of train with the chosen settings ----
    mu, sd = standardize(X)
    Xn = (X - mu) / sd
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    phi = phi_of(Xn, D, omega, b)
    W = ridge_fit(phi, Y, lam).astype(np.float64)

    out = struct.pack("<4i", 0x31524652, d, D, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += omega.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format (see train.py): int32 magic 0x31524652, d, D, C; float32 mu[d], sd[d],
 * Omega[D*d], b[D], W[(D+1)*C]. Feature j = relu(Omega_j . z + b_j); score_c =
 * sum_j feat_j * W[j*C+c] + W[D*C+c]. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x31524652) { fprintf(stderr, "bad magic\n"); return 3; }
    long d = hd[1], D = hd[2], C = hd[3];
    if (d < 1 || D < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * d + D * d + D + (D + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *om = sd + d;
    const float *bv = om + D * d;
    const float *W  = bv + D;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * (D + 1));
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long j = 0; j < d; j++) z[j] = ((float)xi[j] - mu[j]) / sd[j];
        for (long t = 0; t < D; t++) {
            const float *o = om + t * d;
            float a = bv[t];
            for (long j = 0; j < d; j++) a += o[j] * z[j];
            feat[t] = a > 0.0f ? a : 0.0f;
        }
        feat[D] = 1.0f;
        unsigned char best = 0;
        for (long c = 0; c < C; c++) {
            float s = 0.0f;
            for (long t = 0; t <= D; t++) s += feat[t] * W[t * C + c];
            score[c] = s;
            if (c > 0 && score[c] > score[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```