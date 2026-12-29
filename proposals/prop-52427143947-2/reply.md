```hypothesis
Family: label-nystroem — a Nystroem random-landmark RBF kernel feature map feeding a multinomial linear
(softmax) head, distilled into a landmark score table for inference.
Why: kernel methods are the strongest signals on optdigits (krr hit 0.9916 but at 1.6M Ir/item); the
Nystroem trick approximates the RBF kernel with m=160 deterministic landmark pixels, so inference is just
m distances plus an m*C table dot — roughly 12k multiply-adds per item, well under label-gbdt's 41743
instructions — while a linear head on kernel features should land near 0.98+, matching or beating gbdt
at a fraction of the cost. Fully deterministic: fixed-seed landmark subsample, median-heuristic gamma,
full-batch Adam (no shuffling). Failure signature: if dev accuracy stays below ~0.975 while cost is low,
the 160-landmark approximation is too coarse and landmarks should be increased or gamma ensembled.
```
```python
"""Nystroem RBF landmark approximation + multinomial logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, full-batch, no shuffle)
Pixels are z-scored per column; m landmarks are sampled with a fixed seed; gamma = 1/median pairwise
squared distance on a fixed subsample; features phi(x) = K(x, landmarks) @ A with A = K_mm^{-1/2};
softmax trained by full-batch Adam. Weights store M = A @ W so inference is K(x,L) @ M + b.
Format: int32 magic 0x4E595331, d, m, C; float32 gamma, mu[d], sd[d], L[m*d], M[m*C], b[C]."""
import json, struct, sys

import numpy as np

M_LAND, SEED, EPOCHS, LR, L2 = 160, 1, 600, 0.02, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rbf(D2, gamma):
    return np.exp(-gamma * np.maximum(D2, 0.0))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    mu = X.astype(np.float64).mean(0)
    sd = X.astype(np.float64).std(0)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float64) - mu) / sd
    rng = np.random.default_rng(SEED)

    # landmarks and gamma (deterministic)
    m = min(M_LAND, n)
    idx = rng.choice(n, m, replace=False)
    L = Z[idx]
    g_idx = rng.choice(n, min(n, 500), replace=False)
    Zg = Z[g_idx]
    ng = Zg.shape[0]
    Dg = ((Zg * Zg).sum(1)[:, None] + (Zg * Zg).sum(1)[None, :] - 2.0 * Zg @ Zg.T)
    Dg = np.maximum(Dg, 0.0)
    iu = np.triu_indices(ng, 1)
    med = np.median(Dg[iu])
    gamma = 1.0 / med if med > 0 else 1.0 / d

    # Nystroem map
    L2s = (L * L).sum(1)
    Dmm = np.maximum(L2s[:, None] + L2s[None, :] - 2.0 * L @ L.T, 0.0)
    Kmm = rbf(Dmm, gamma)
    Kmm = 0.5 * (Kmm + Kmm.T)
    lam, V = np.linalg.eigh(Kmm)
    lam = np.maximum(lam, 1e-8)
    A = V / np.sqrt(lam)[None, :]
    Z2s = (Z * Z).sum(1)
    Dnm = np.maximum(Z2s[:, None] + L2s[None, :] - 2.0 * Z @ L.T, 0.0)
    Phi = rbf(Dnm, gamma) @ A

    # full-batch Adam on softmax head
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((m, C))
    b = np.zeros(C)
    mw = np.zeros_like(W); vw = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Phi @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Phi.T @ G + L2 * W
        gb = G.sum(0)
        mw = 0.9 * mw + 0.1 * gW; vw = 0.999 * vw + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    M = A @ W  # logits = K(x,L) @ M + b
    out = struct.pack("<4i", 0x4E595331, d, m, C)
    out += np.array([gamma], "<f8").astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += L.astype("<f4").tobytes()
    out += M.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Nystroem RBF + linear head: ./infer weights.bin in.rec N
 * logits_c = b[c] + sum_m exp(-gamma*||xz-L_m||^2) * M[m*C+c], xz = (x-mu)/sd.
 * Format: int32 magic 0x4E595331, d, m, C; float32 gamma, mu[d], sd[d], L[m*d], M[m*C], b[C]. */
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

static float f32at(const unsigned char *p) {
    union { uint32_t u; float f; } c;
    c.u = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
    return c.f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(w, "\x31\x59\x59\x4e", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, m, C;
    memcpy(&d, w + 4, 4); memcpy(&m, w + 8, 4); memcpy(&C, w + 12, 4);
    if (d < 1 || d > 4096 || m < 1 || m > 65536 || C < 1 || C > 256 ||
        nw != 20L + 4L * (1 + 2L * d + (long)m * d + (long)m * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float gamma = f32at(w + 16);
    if (!(gamma > 0.0f)) { fprintf(stderr, "bad gamma\n"); return 3; }
    const unsigned char *mu = w + 20, *sd = mu + 4L * d, *L = sd + 4L * d;
    const unsigned char *M = L + 4L * m * d, *bb = M + 4L * m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xz = malloc(sizeof(double) * d);
    double *K = malloc(sizeof(double) * m);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            double sdv = f32at(sd + 4L * j);
            xz[j] = ((double)xi[j] - f32at(mu + 4L * j)) / (sdv != 0.0 ? sdv : 1.0);
        }
        for (int u = 0; u < m; u++) {
            double dd = 0.0;
            const unsigned char *lp = L + 4L * u * d;
            for (int j = 0; j < d; j++) {
                double e = xz[j] - (double)f32at(lp + 4L * j);
                dd += e * e;
            }
            K[u] = exp(-gamma * dd);
        }
        for (int c = 0; c < C; c++) {
            double acc = (double)f32at(bb + 4L * c);
            for (int u = 0; u < m; u++) acc += K[u] * (double)f32at(M + 4L * ((long)u * C + c));
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```