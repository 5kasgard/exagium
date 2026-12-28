```hypothesis
Family: label-rbfprotos — an RBF prototype network (kernel features over learned per-class k-means
prototypes, solved by closed-form ridge regression to one-hot targets; no iterative SGD, fully seeded).
Why here: optdigits digits form tight per-class clusters in 64-d count space; ~20-30 Gaussian bumps per
class capture the manifolds far better than a single linear hyperplane per class (label-linear 0.9613)
and rival trees/MLPs, while inference is ~P table-ish inner products over the ~30 nonzero pixels only
(plus P expf), far below label-knn (2.2M Ir/item) and comparable to or below label-gbdt's 41743 Ir/item.
Per-prototype widths (mean same-class prototype distance) give locality that label-linear lacks.
Settings (prototypes/class, ridge lambda) are chosen on the tuning split (last 20% of train.in), then
refit on all of train. Failure mode: if tuned dev accuracy lands below ~0.975 (i.e. does not match or
beat label-gbdt 0.9791 at comparable or lower cost), the locality assumption is wrong and the family fails.
```

```python
"""label-rbfprotos: RBF prototype network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per-class k-means prototypes (kmeans++ init, fixed seed); RBF features exp(-||x-mu||^2 / (2 s^2)) with
per-prototype width s^2 = mean squared distance to other same-class prototypes; ridge regression in
closed form to one-hot targets (with bias). Settings picked on the tuning split (last 20% of train.in,
file order), then refit on all of train.
Weights: int32 magic 0x50464252 ('RBFP'), d, P, C; float32 mu[P][d], inv[P] (=1/(2 s^2)), W2[P][C], b2[C]."""
import json, struct, sys

import numpy as np

SEED = 1
GRID_PER_CLASS = [10, 20, 30]
GRID_LAM = [1e-2, 1e-1, 1.0]
KMEANS_ITERS = 15
MAGIC = 0x50464252


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sqdists(A, B):
    a2 = (A * A).sum(1)[:, None]
    b2 = (B * B).sum(1)[None, :]
    D = a2 + b2 - 2.0 * (A @ B.T)
    return np.maximum(D, 0.0)


def kmeans(Xc, m, rng):
    n = len(Xc)
    chosen = [int(rng.integers(n))]
    d = sqdists(Xc, Xc[chosen])
    for _ in range(1, m):
        mind = d.min(1)
        tot = mind.sum()
        if tot <= 1e-12:
            j = int(rng.integers(n))
        else:
            j = int(rng.choice(n, p=mind / tot))
        chosen.append(j)
        d = np.minimum(d, sqdists(Xc, Xc[j:j + 1]))
    C = Xc[chosen].copy()
    for _ in range(KMEANS_ITERS):
        D = sqdists(Xc, C)
        lab = D.argmin(1)
        new = C.copy()
        for j in range(m):
            mask = lab == j
            if mask.any():
                new[j] = Xc[mask].mean(0)
            else:
                new[j] = Xc[int(rng.integers(n))]
        if np.allclose(new, C):
            C = new
            break
        C = new
    return C


def fit(X, y, d, Cn, per_class, lam, rng):
    protos, owner = [], []
    for c in range(Cn):
        Xc = X[y == c]
        m = min(per_class, len(Xc))
        if m == 0:
            continue
        C = kmeans(Xc, m, rng)
        protos.append(C)
        owner.extend([c] * m)
    MU = np.concatenate(protos, 0)
    owner = np.array(owner)
    P = len(MU)
    s2 = np.empty(P)
    for p in range(P):
        same = np.where(owner == owner[p])[0]
        same = same[same != p]
        if len(same) == 0:
            s2[p] = 10.0
        else:
            s2[p] = max(sqdists(MU[p:p + 1], MU[same]).mean(), 1e-3)
    inv = 1.0 / (2.0 * s2)
    K = np.exp(-sqdists(X, MU) * inv[None, :])
    F = np.concatenate([K, np.ones((len(X), 1))], 1)
    Y = np.zeros((len(X), Cn))
    Y[np.arange(len(X)), y] = 1.0
    A = F.T @ F + lam * np.eye(P + 1)
    W = np.linalg.solve(A, F.T @ Y)
    return MU, inv, W[:-1], W[-1]


def predict(MU, inv, W, b, X):
    K = np.exp(-sqdists(X, MU) * inv[None, :])
    return (K @ W + b).argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Cn = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    ntr = n - n // 5  # tuning split: last 20% in file order
    best, best_pc, best_lam = -1.0, GRID_PER_CLASS[0], GRID_LAM[0]
    for pc in GRID_PER_CLASS:
        for lam in GRID_LAM:
            rng = np.random.default_rng(SEED)
            MU, inv, W, b = fit(X[:ntr], y[:ntr], d, Cn, pc, lam, rng)
            acc = float((predict(MU, inv, W, b, X[ntr:]) == y[ntr:]).mean())
            if acc > best:
                best, best_pc, best_lam = acc, pc, lam
    rng = np.random.default_rng(SEED)
    MU, inv, W, b = fit(X, y, d, Cn, best_pc, best_lam, rng)
    P = len(MU)
    out = struct.pack("<4i", MAGIC, d, P, Cn)
    out += np.ascontiguousarray(MU, dtype="<f4").tobytes()
    out += np.ascontiguousarray(inv, dtype="<f4").tobytes()
    out += np.ascontiguousarray(W, dtype="<f4").tobytes()
    out += np.ascontiguousarray(b, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfprotos inference: ./infer weights.bin in.rec N
 * Score_c = b2[c] + sum_p exp(-||x-mu_p||^2 * inv_p) * W2[p][c]; argmax, first max wins.
 * Weights: int32 magic 0x50464252, d, P, C; float32 mu[P][d], inv[P], W2[P][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x50464252) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d < 1 || P < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 4L * ((long)P * d + P + (long)P * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *inv = mu + (long)P * d;
    const float *W2 = inv + P;
    const float *b2 = W2 + (long)P * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *nzj = malloc(sizeof(int) * (d > 0 ? d : 1));
    float *nzv = malloc(sizeof(float) * (d > 0 ? d : 1));
    float *e = malloc(sizeof(float) * P);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int nnz = 0;
        for (int j = 0; j < d; j++)
            if (xi[j]) { nzj[nnz] = j; nzv[nnz] = (float)xi[j]; nnz++; }
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *mp = mu + (long)p * d;
            for (int t = 0; t < nnz; t++) { float v = nzv[t]; dist += v * (v - 2.0f * mp[nzj[t]]); }
            e[p] = expf(-dist * inv[p]);
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int p = 0; p < P; p++) {
            float ep = e[p];
            const float *wp = W2 + (long)p * C;
            for (int c = 0; c < C; c++) s[c] += ep * wp[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```