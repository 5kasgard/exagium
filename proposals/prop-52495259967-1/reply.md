```hypothesis
Family: label-rbfnet — an RBF network: per-class k-means centers, Gaussian activations exp(-gamma*||s*x - c||^2), and a closed-form ridge readout to class logits. This is new (existing families are linear tables, MLP, trees, kNN, n-tuple, n-gram).
Why it should do well: optdigits is small (2867 items, 64 ordinal bytes), classes are clusters in pixel space, so a few dozen tuned Gaussian centers capture the digit manifolds while the ridge readout avoids kNN's store-everything cost. Per-item cost is M*d multiply-adds plus M exps (M~40-80) => ~10-20k instructions, well under label-knn and likely near label-gbdt with better accuracy; hyperparameters (M, gamma, lambda) are chosen on the tuning split only, then retrained on all of train. Weights are deterministic (fixed seed, fixed k-means iterations, closed-form solve) so byte-identical retraining holds.
Falsification: if tuned dev accuracy is < ~0.975 (i.e., not matching label-gbdt 0.9791) or its ns/item exceeds ~4500, the Gaussian-center hypothesis fails and this family should be dropped.
```

```python
"""label-rbfnet: RBF network for label tasks with fixed-size ordinal byte items.
Per-class k-means centers (k-means++ init, fixed seed, fixed iterations), Gaussian features
exp(-gamma * ||s*(x - c)||^2) with per-byte std scaling s, ridge (closed form) readout to one-hot targets.
Hyperparameters (M total centers, gamma, lambda) chosen on the tuning split (last 20% of train.in, file order),
then the final model is trained on all of train. Deterministic: seed 1, single process, numpy only.
Weights format: int32 magic 0x52424631, d, M, C; float32 gamma; float32 s[d];
float32 centers[M*d] (row-major); float32 beta[M*C] (row-major).
Run: python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, struct, sys
import numpy as np

SEED = 1
GRID_M = [20, 40, 80]
GRID_G = [0.5, 2.0, 8.0, 32.0]
GRID_L = [1e-2, 1e-3]
KM_ITERS = 25


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(Xc, k, rng):
    n = len(Xc)
    k = min(k, n)
    # k-means++ init (deterministic via rng)
    centers = [Xc[rng.integers(n)]]
    d2 = ((Xc - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        tot = d2.sum()
        if tot <= 0:
            centers.append(Xc[rng.integers(n)])
            d2 = ((Xc - np.array(centers[-1])) ** 2).sum(1)
            continue
        r = rng.random() * tot
        j = int(np.searchsorted(np.cumsum(d2), r))
        j = min(j, n - 1)
        centers.append(Xc[j])
        d2 = np.minimum(d2, ((Xc - centers[-1]) ** 2).sum(1))
    C = np.array(centers, dtype=np.float64)
    for _ in range(KM_ITERS):
        dist2 = ((Xc[:, None, :] - C[None, :, :]) ** 2).sum(2)
        lab = dist2.argmin(1)
        new = C.copy()
        for m in range(k):
            sel = Xc[lab == m]
            if len(sel):
                new[m] = sel.mean(0)
        if np.allclose(new, C, atol=1e-10):
            C = new
            break
        C = new
    return C


def fit(X, y, d, C, M, gamma, lam, rng):
    # per-class k-means, M/10 centers per class (at least 1)
    cols = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        kc = max(1, M // C)
        cols.append(kmeans(Xc, kc, rng))
    cents = np.concatenate(cols, 0)
    Mtot = len(cents)
    Phi = np.exp(-gamma * ((X[:, None, :] - cents[None, :, :]) ** 2).sum(2))
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    A = Phi.T @ Phi + lam * Mtot * np.eye(Mtot)
    b = Phi.T @ Y
    beta = np.linalg.solve(A, b)
    return cents, beta


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    s = X.std(0)
    s[s == 0] = 1.0
    Xs = X / s

    cut = int(0.8 * n)  # tuning split = last 20%, file order
    Xt, yt, Xv, yv = Xs[:cut], y[:cut], Xs[cut:], y[cut:]

    best = None  # (acc, -M, gamma, lam, M)
    for M in GRID_M:
        rng = np.random.default_rng(SEED)
        cents, beta = fit(Xt, yt, d, C, M, 1.0, 1.0, rng)  # k-means depends on M only
        for gamma in GRID_G:
            Phiv = np.exp(-gamma * ((Xv[:, None, :] - cents[None, :, :]) ** 2).sum(2))
            Phit = np.exp(-gamma * ((Xt[:, None, :] - cents[None, :, :]) ** 2).sum(2))
            Y = np.zeros((cut, C)); Y[np.arange(cut), yt] = 1.0
            for lam in GRID_L:
                A = Phit.T @ Phit + lam * len(cents) * np.eye(len(cents))
                bb = Phit.T @ Y
                b2 = np.linalg.solve(A, bb)
                acc = float((Phiv @ b2).argmax(1) == yv).mean() if False else float(((Phiv @ b2).argmax(1) == yv).mean())
                key = (acc, -M, -gamma, lam)
                if best is None or key > best[0]:
                    best = (key, M, gamma, lam)
    _, M, gamma, lam = best

    rng = np.random.default_rng(SEED)
    cents, beta = fit(Xs, y, d, C, M, gamma, lam, rng)
    Mtot = len(cents)
    out = struct.pack("<4i", 0x52424631, d, Mtot, C)
    out += struct.pack("<f", gamma)
    out += s.astype("<f4").tobytes()
    out += cents.astype("<f4").tobytes()
    out += beta.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfnet inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52424631, d, M, C; float32 gamma; float32 s[d];
 * float32 centers[M*d]; float32 beta[M*C]. Input records: 4-byte LE length + d bytes.
 * Output: one byte per record, argmax class (first max wins). */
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
    if (nw < 20 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, M, C;
    memcpy(&d, wb + 4, 4); memcpy(&M, wb + 8, 4); memcpy(&C, wb + 12, 4);
    float gamma;
    memcpy(&gamma, wb + 16, 4);
    if (d < 1 || M < 1 || C < 1 || C > 256 || gamma <= 0.0f ||
        nw != 20L + 4L * ((long)d + (long)M * d + (long)M * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *s = (const float *)(wb + 20);
    const float *cent = s + d;
    const float *beta = cent + (long)M * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * M);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            float acc = 0.0f;
            const float *c = cent + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - s[j] * c[j];
                acc += diff * diff;
            }
            phi[m] = expf(-gamma * acc);
        }
        for (int cc = 0; cc < C; cc++) {
            float a = 0.0f;
            for (int m = 0; m < M; m++) a += phi[m] * beta[(long)m * C + cc];
            sc[cc] = a;
        }
        unsigned char best = 0;
        for (int cc = 1; cc < C; cc++) if (sc[cc] > sc[best]) best = (unsigned char)cc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```