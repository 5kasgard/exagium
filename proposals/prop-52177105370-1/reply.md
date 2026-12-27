```hypothesis
Family: label-rff — Random Fourier Feature ridge classifier (Rahimi & Recht 2007). A fixed random
set of D cosine features cos(g_d·x/σ + b_d) with g ~ N(0,I) approximates the RBF kernel
exp(-||x-y||²/2σ²); a closed-form ridge solve on top gives kernel-machine accuracy (RBF-SVM-class)
without any iterative or greedy fitting. Optdigits is exactly where RBF kernels shine (low-dim,
count-valued, ~98%+ known), so this should beat label-gbdt's 0.9791 while inference is one D×64
dot-product pass plus a D×C matvec — comparable or cheaper cost per item than gbdt's 41743 Ir.
Settings (σ, λ, D) are chosen on the card's tuning split (last 20% of train.in, file order), then
refit on all of train. Failure mode: if RFF ridge with the tuned budget scores below 0.9791 on dev,
the kernel approximation is too coarse and the family does not work here.
```

```python
"""label-rff: Random Fourier Feature ridge classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features f_k(x) = cos(g_k · x / sigma + b_k), g_k ~ N(0,1)^d, b_k ~ U[0,2pi); this feature map has
E[f(x)f(y)] = exp(-||x-y||^2 / (2 sigma^2)) (Rahimi & Recht 2007). Multiclass ridge in closed form.
Hyperparameters (sigma, lambda) chosen on the card's tuning split = last 20% of train.in in file
order, then refit on all of train. Weights: int32 magic 0x31464652, d, D, C; float32 G[D][d]
(already divided by sigma), b[D], W2[D][C], bias[C]."""
import json, struct, sys

import numpy as np

SEED = 1
D = 512
SIGMAS = (8.0, 12.0, 16.0)
LAMBDAS = (0.1, 1.0, 10.0)
MAGIC = 0x31464652


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, G, bphi, sigma):
    return np.cos((X / sigma) @ G.T + bphi)


def fit(Z, Y, lam):
    Yc = Y - Y.mean(axis=0)
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    W = np.linalg.solve(A, Z.T @ Yc)
    return W, Y.mean(axis=0)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0

    rng = np.random.default_rng(SEED)
    G = rng.standard_normal((D, d))
    bphi = rng.uniform(0.0, 2.0 * np.pi, D)

    # ---- tuning split: last 20% of train.in in file order ----
    ntr = n - n // 5
    Xtr, Xtu = X[:ntr], X[ntr:]
    Ytr, ytu = Y[:ntr], y[ntr:]

    best = None  # (acc, -sigma_index, -lambda_index) maximized => deterministic tie-break to earlier grid point
    for si, sigma in enumerate(SIGMAS):
        Ztr = feats(Xtr, G, bphi, sigma)
        Ztu = feats(Xtu, G, bphi, sigma)
        for li, lam in enumerate(LAMBDAS):
            W, bias = fit(Ztr, Ytr, lam)
            pred = np.argmax(Ztu @ W + bias, axis=1)
            acc = float((pred == ytu).mean())
            key = (acc, -si, -li)
            if best is None or key > best[0]:
                best = (key, sigma, lam)
    _, sigma, lam = best

    # ---- final fit on all of train with the chosen settings ----
    Z = feats(X, G, bphi, sigma)
    W, bias = fit(Z, Y, lam)

    Gw = (G / sigma).astype("<f4")
    bw = bphi.astype("<f4")
    W2 = W.astype("<f4")
    b2 = bias.astype("<f4")
    out = struct.pack("<4i", MAGIC, d, D, C)
    out += Gw.tobytes() + bw.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Score_k(x) = bias[k] + sum_k' cos(G[k'] . (x/sigma) + b[k']) * W2[k'][k]; argmax wins (first max).
 * Weights: int32 magic 0x31464652, d, D, C; float32 G[D][d], b[D], W2[D][C], bias[C]. */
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

/* cos(x) with fast range reduction to [-pi/2, pi/2] plus a degree-9 minimax-style polynomial.
 * Deterministic; accuracy ~1e-6 over the weight/feature ranges used here. */
static float fcos(float x) {
    float t = x * 0.31830988618f;
    int k = (int)(t + (t >= 0.0f ? 0.5f : -0.5f));
    float r = x - (float)k * 3.14159265359f;
    float r2 = r * r;
    float c = 1.0f + r2 * (-0.5f + r2 * (0.04166666790f + r2 * (-0.001388888922f +
               r2 * (0.00002480158755f - r2 * 0.0000002755731922f))));
    return (k & 1) ? -c : c;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || D < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)D * d + D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *G = (const float *)(hd + 4);
    const float *B = G + (long)D * d;
    const float *W2 = B + D;
    const float *bias = W2 + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *acc = malloc(sizeof(float) * C);
    float xs[4096];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xs[j] = (float)xi[j];
        for (int u = 0; u < D; u++) {
            const float *g = G + (long)u * d;
            float s = B[u];
            for (int j = 0; j < d; j++) s += g[j] * xs[j];
            h[u] = fcos(s);
        }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int u = 0; u < D; u++) {
            float hu = h[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) acc[c] += hu * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```