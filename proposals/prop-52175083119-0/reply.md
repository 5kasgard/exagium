```hypothesis
Family: RBF prototype network (kernel prototype classifier, "label-rbfnet"). Per class, run deterministic
k-means++ to get P prototypes; features are exp(-d2/sigma2) with per-pixel inverse-std scaling (sigma tied
to the mean nearest-prototype distance, factor tuned on the card's tuning split); a multinomial softmax
head on these features is trained full-batch with Adam. Why here: optdigits classes are compact blobs in
64-d count space, so a few prototypes per class + smooth RBF features behave like a low-rank kernel
machine (krr reached 0.9916) but infer costs only K*d fused multiply-adds plus K exps, far below full-kernel
cost and comparable to mlp2l. Expected ~0.985-0.99 dev, beating label-gbdt's 0.9791. Failure signal: if
tuned dev accuracy stays <= 0.98 or below the linear/prototype baselines, RBF features do not fit this
data better than discriminative MLPs and the family should be dropped.
```

```python
"""RBF prototype network for label tasks with fixed-size byte items (MAGIC 0x31504252 'RBP1').
Per class: deterministic k-means++ prototypes; features phi_k = exp(-sum_j ((x_j*w_j - p_j*w_j)^2)/(2*s2)),
w_j = 1/max(pixel std, 1), s2 = f * mean nearest-prototype squared distance; softmax head trained full-batch
Adam. P and factor f are chosen on the tuning split (last 20% of train.in, file order), then retrained on
all of train. Deterministic: seed 1, single thread, one process.
Weights: int32 magic, d, K, C; float32 w[d], pw[K][d] (prototypes pre-scaled by w), sig[K], W[K][C], b[C].
python3 -s -P train.py card.json train.in train.key weights.bin"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

MAGIC = 0x31504252
SEED = 1
P_GRID = (6, 10, 14)
SIG_GRID = (0.5, 1.0, 2.0)
KMEANS_IT = 30
EPOCHS_SEL, EPOCHS_FULL = 100, 300
LR, L2, EPS = 0.05, 1e-4, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng):
    n = len(X)
    i0 = int(rng.integers(n))
    d2 = ((X - X[i0]) ** 2).sum(1)
    idx = [i0]
    for _ in range(k - 1):
        tot = d2.sum()
        i = int(rng.choice(n, p=d2 / tot)) if tot > 0 else int(rng.integers(n))
        idx.append(i)
        d2 = np.minimum(d2, ((X - X[i]) ** 2).sum(1))
    Cc = X[np.array(idx)].copy()
    for _ in range(KMEANS_IT):
        D = ((X[:, None, :] - Cc[None, :, :]) ** 2).sum(-1)
        lab = D.argmin(1)
        for j in range(k):
            m = lab == j
            Cc[j] = X[m].mean(0) if m.any() else X[int(rng.integers(n))]
    return Cc


def build(X, y, C, P, f, rng):
    d = X.shape[1]
    w = 1.0 / np.maximum(X.std(0), 1.0)
    parts = []
    for c in range(C):
        Xc = X[y == c].astype(np.float64)
        if len(Xc):
            parts.append(kmeans(Xc, min(P, len(Xc)), rng))
    Cs = np.vstack(parts)
    K = len(Cs)
    Pw = Cs * w
    D2 = ((X.astype(np.float64)[:, None, :] * w - Pw[None, :, :]) ** 2).sum(-1)
    base = D2.min(1).mean()
    s2 = f * (base if base > 0 else 1.0)
    Phi = np.exp(-D2 / (2.0 * s2))
    return w, Pw, np.full(K, -1.0 / (2.0 * s2)), Phi


def fit_softmax(Phi, y, C, epochs):
    n, K = Phi.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((K, C))
    b = np.zeros(C)
    mW = vW = mb = vb = 0.0
    for t in range(1, epochs + 1):
        S = Phi @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Phi.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + EPS)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + EPS)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    nt = n - n // 5
    rng = np.random.default_rng(SEED)

    best_acc, best_cfg = -1.0, None
    for P in P_GRID:
        for f in SIG_GRID:
            w, Pw, sig, Phi = build(X[:nt], y[:nt], C, P, f, rng)
            W, b = fit_softmax(Phi, y[:nt], C, EPOCHS_SEL)
            D2v = ((X[nt:].astype(np.float64)[:, None, :] * w - Pw[None, :, :]) ** 2).sum(-1)
            Phv = np.exp(-D2v / (-2.0 * sig[0]))
            pred = (Phv @ W + b).argmax(1)
            acc = float((pred == y[nt:]).mean())
            if acc > best_acc + 1e-12 or (abs(acc - best_acc) <= 1e-12 and best_cfg is not None and (P, f) < best_cfg):
                best_acc, best_cfg = acc, (P, f)
    P, f = best_cfg

    w, Pw, sig, Phi = build(X, y, C, P, f, rng)
    W, b = fit_softmax(Phi, y, C, EPOCHS_FULL)
    K = len(Pw)
    out = struct.pack("<4i", MAGIC, X.shape[1], K, C)
    out += w.astype("<f4").tobytes()
    out += Pw.astype("<f4").tobytes()
    out += sig.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* RBF prototype network for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x31504252, d, K, C; float32 w[d], pw[K][d], sig[K], W[K][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31504252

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
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || K < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d + (long)K * d + K + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w = (const float *)(hd + 4), *pw = w + d, *sig = pw + (long)K * d;
    const float *W = sig + K, *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * K), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < K; u++) {
            const float *p = pw + (long)u * d;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float e = (float)xi[j] * w[j] - p[j];
                d2 += e * e;
            }
            phi[u] = expf(sig[u] * d2);
        }
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int u = 0; u < K; u++) {
            float h = phi[u];
            const float *wr = W + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += h * wr[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```