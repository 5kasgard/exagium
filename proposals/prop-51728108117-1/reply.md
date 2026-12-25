```hypothesis
Family: label-nystrom-rbf — kernel ridge regression with an RBF kernel approximated by Nyström landmarks. Because a squared Euclidean distance is additive over the 64 pixels, the kernel can be exported exactly as per-byte lookup tables T[j][v][r] = exp(-(v - c_rj)^2 / 2σ²); inference is 64·R table lookups/additions plus an R×C dot product — same table format trick as label-linear but with a much more expressive nonlinear kernel. Kernel ridge on optdigits should reach ~0.98-0.985, beating GBDT (0.9791) at comparable or lower cost. σ and λ are tuned on the last 20% of train.in only, then refit on all of train. Failure mode: if no (σ, λ) in the grid beats 0.9791 on the tuning split, the family underperforms and should be dropped; if tuned accuracy is high but dev drops below GBDT, the approximation R is too small.
```
```python
"""label-nystrom-rbf: RBF kernel ridge via Nyström landmarks for label tasks with fixed-size bytes.
Because squared distance is additive over bytes, the kernel becomes per-byte lookup tables:
weights.bin = magic 0x4E595332, int32 d, R, C, sigma_x100, then float32 T[d][256][R]
(T[j][v][r] = exp(-(v - L[r,j])^2 / (2 sigma^2))), then float32 W[(R+1)][C] (last row = bias).
sigma and lambda are chosen on the last 20% of train.in (file order), then refit on all of train.
Deterministic: fixed seeds, closed-form solve, single process.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, struct, sys

import numpy as np

MAGIC = 0x4E595332
R_LM = 300
SEED = 1
SIGMAS = [3.0, 6.0, 12.0, 24.0, 48.0]
LAMBDAS = [0.03, 0.3, 3.0, 30.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def phi(X, L, sigma):
    """Nyström RBF features: exp(-||x - c||^2 / (2 sigma^2)), X (n,d), L (R,d)."""
    x2 = (X.astype(np.float64) ** 2).sum(1)[:, None]
    l2 = (L.astype(np.float64) ** 2).sum(1)[None, :]
    d2 = x2 + l2 - 2.0 * (X.astype(np.float64) @ L.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-d2 / (2.0 * sigma * sigma))


def fit(X, y, C, L, sigma, lam):
    Z = phi(X, L, sigma)
    Z = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    Y = np.zeros((len(y), C), np.float64)
    Y[np.arange(len(y)), y] = 1.0
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    A[-1, -1] -= lam  # don't penalize the bias
    W = np.linalg.solve(A, Z.T @ Y)
    return W  # (R+1, C)


def predict(X, L, sigma, W):
    return (phi(X, L, sigma) @ W[:-1] + W[-1]).argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ntr = n - n // 5  # tuning split = last 20% in file order
    rng = np.random.default_rng(SEED)

    # ---- choose (sigma, lam) on the tuning split only ----
    m = ntr
    Rt = min(R_LM, m)
    idx = np.sort(rng.choice(m, Rt, replace=False))
    Lt = X[idx].astype(np.float64)
    best = None
    for sigma in SIGMAS:
        Zt = np.concatenate([phi(X[:m], Lt, sigma), np.ones((m, 1))], axis=1)
        Y = np.zeros((m, C), np.float64)
        Y[np.arange(m), y[:m]] = 1.0
        G = Zt.T @ Zt
        B = Zt.T @ Y
        for lam in LAMBDAS:
            A = G + lam * np.eye(Rt + 1)
            A[-1, -1] -= lam
            W = np.linalg.solve(A, B)
            acc = float((predict(X[m:], Lt, sigma, W) == y[m:]).mean())
            if best is None or acc > best[0]:
                best = (acc, sigma, lam)
    _, sigma, lam = best

    # ---- refit on all of train with the chosen settings ----
    R = min(R_LM, n)
    idx = np.sort(rng.choice(n, R, replace=False))
    L = X[idx].astype(np.float64)
    W = fit(X, y, C, L, sigma, lam)

    T = np.empty((d, 256, R), np.float32)
    v = np.arange(256, dtype=np.float64)[:, None]
    for j in range(d):
        T[j] = np.exp(-((v - L[:, j]) ** 2) / (2.0 * sigma * sigma)).T.astype(np.float32)

    hdr = struct.pack("<5i", MAGIC, d, R, C, int(round(sigma * 100)))
    out = hdr + T.astype("<f4").tobytes() + W.astype(np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-nystrom-rbf inference: ./infer weights.bin in.rec N
 * score(x)_c = sum_j T[j][x_j] . W[:,c] + W[R][c]; output argmax (first max wins).
 * Format: int32 magic 0x4E595332, d, R, C, sigma_x100; float32 T[d][256][R]; float32 W[(R+1)][C]. */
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
    if (nw < 20 || hd[0] != 0x4E595332) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || R < 1 || R > 65536 || C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)d * 256 * R + (long)(R + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 5), *W = T + (long)d * 256 * R;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)R);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * R;
            for (int r = 0; r < R; r++) acc[r] += t[r];
        }
        const float *bias = W + (long)R * C;
        for (int c = 0; c < C; c++) {
            float sc = bias[c];
            const float *w = W + c;
            for (int r = 0; r < R; r++) sc += acc[r] * w[(long)r * C];
            s[c] = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```