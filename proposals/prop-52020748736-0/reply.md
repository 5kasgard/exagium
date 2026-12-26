```hypothesis
Family: label-rbfnet — a Gaussian radial-basis-function network. k-means (k-means++ init, fixed seed)
places M prototypes in z-scored pixel space; a softmax readout on exp(-d2/s) features is trained
discriminatively with Adam. M and the width s are chosen on the card's tuning split (last 20% of
train.in), then everything is recomputed on all of train.
Why it should do well: optdigits is a small, low-dimensional (64-d) problem where class-conditional
densities are well covered by a few dozen prototypes; a *trained* RBF readout should beat the
untrained-proto family (0.9759) and plausibly label-gbdt (0.9791). Cost is O(d*M) adds plus M exps,
and the per-(dim,value,center) squared-difference table means inference is pure table lookups+adds
(plus one expf per center), so ~5–10k Ir/item — near label-mlp16's cost, far below label-gbdt.
Falsified if: tuned dev accuracy < ~0.975 (RBF smoothing too coarse for the digit shapes) or
cost per item exceeds ~15k Ir; then it is not on the accuracy-cost front and should be dropped.
```

```python
"""Gaussian RBF network for label tasks with fixed-size byte items (label-rbfnet).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process)
k-means++ centers in z-scored space, softmax readout on exp(-d2/s) trained with Adam.
M and s tuned on the last 20% of train.in (file order), then recomputed on all of train.
Weights: int32 magic 0x31464252, d, M, C; float32 T[d][256][M] with T[j][v][m] = ((v-mu_j)*inv_j)^2 / s;
float32 W2[M][C], b2[C]. Inference: d2[m] = sum_j T[j][x_j][m]; h = exp(-d2); scores = b2 + h @ W2."""
import json, math, struct, sys

import numpy as np

SEED = 1
MS = (24, 48, 96)
SS = (10.0, 20.0, 40.0)
LR, L2, EPOCHS, BATCH = 0.02, 1e-4, 300, 128


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(Xz, M, rng):
    n = len(Xz)
    centers = [Xz[rng.integers(n)]]
    d2 = ((Xz - centers[0]) ** 2).sum(1)
    for _ in range(M - 1):
        tot = d2.sum()
        if tot <= 0:
            i = rng.integers(n)
        else:
            i = rng.choice(n, p=d2 / tot)
        centers.append(Xz[i])
        d2 = np.minimum(d2, ((Xz - Xz[i]) ** 2).sum(1))
    Cn = np.array(centers)
    x2 = (Xz ** 2).sum(1)
    for _ in range(25):
        dist = x2[:, None] + (Cn ** 2).sum(1)[None, :] - 2.0 * (Xz @ Cn.T)
        lab = dist.argmin(1)
        for m in range(M):
            sel = Xz[lab == m]
            if len(sel):
                Cn[m] = sel.mean(0)
            else:
                Cn[m] = Xz[dist[np.arange(n), lab].argmax()]
    return Cn


def readout(phi, y, C, rng):
    n, M = phi.shape
    W = np.zeros((M, C)); b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            nb = len(idx)
            S = phi[idx] @ W + b
            S -= S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            P[np.arange(nb), y[idx]] -= 1.0
            gW = phi[idx].T @ P / nb + L2 * W
            gb = P.sum(0) / nb
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def rbf_phi(Xz, Cn, s):
    d2 = ((Xz ** 2).sum(1)[:, None] + (Cn ** 2).sum(1)[None, :] - 2.0 * (Xz @ Cn.T)).clip(0)
    return np.exp(-d2 / s)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    nt = n - n // 5  # tuning split: last 20% in file order
    best, best_cfg = -1.0, None
    for M in MS:
        rng = np.random.default_rng(SEED)
        Xtr = X[:nt].astype(np.float64)
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1.0
        Xz_tr = (Xtr - mu) / sd
        Xz_va = ((X[nt:].astype(np.float64)) - mu) / sd
        Cn = kmeans(Xz_tr, M, np.random.default_rng(SEED))
        for s in SS:
            rg = np.random.default_rng(SEED + 1)
            W, b = readout(rbf_phi(Xz_tr, Cn, s), y[:nt], C, rg)
            phi_va = rbf_phi(Xz_va, Cn, s)
            acc = float(((phi_va @ W + b).argmax(1) == y[nt:]).mean())
            if acc > best:
                best, best_cfg = acc, (M, s)
    M, s = best_cfg
    Xz = (X.astype(np.float64) - X.mean(0)) / np.where(X.std(0) == 0, 1.0, X.std(0))
    Cn = kmeans(Xz, M, np.random.default_rng(SEED))
    W, b = readout(rbf_phi(Xz, Cn, s), y, C, np.random.default_rng(SEED + 1))
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    inv = 1.0 / sd
    j = np.arange(d)[:, None, None]
    v = np.arange(256)[None, :, None]
    T = (((v - mu[j, :, :]) * inv[j, :, :]) ** 2 / s).astype(np.float32)  # (d,256,M)
    out = (struct.pack("<4i", 0x31464252, d, M, C)
           + np.ascontiguousarray(T).astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Gaussian RBF network for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x31464252, d, M, C; float32 T[d][256][M]; float32 W2[M][C]; float32 b2[C]. */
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
    if (nw < 16 || hd[0] != 0x31464252) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || M < 1 || M > 65536 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * M + (long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *W2 = T + (long)d * 256 * M, *b2 = W2 + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *d2 = malloc(sizeof(float) * M), *h = malloc(sizeof(float) * M), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) d2[m] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *row = T + ((long)j * 256 + xi[j]) * M;
            for (int m = 0; m < M; m++) d2[m] += row[m];
        }
        for (int m = 0; m < M; m++) h[m] = expf(-d2[m]);
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int m = 0; m < M; m++) {
            float hm = h[m];
            const float *w = W2 + (long)m * C;
            for (int c = 0; c < C; c++) s[c] += hm * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```