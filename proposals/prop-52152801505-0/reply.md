```hypothesis
Family: label-miknn — mutual-information-weighted, prototype-condensed k-nearest-neighbours. Optdigits digits live on a smooth manifold where local neighbour voting beats global linear boundaries (plain kNN already gets 0.9718). Two fixes target its weaknesses: (1) pixelwise mutual information with the class down-weights background pixels that only add noise to distances, typically pushing accuracy above plain kNN toward gbdt level; (2) k-means prototypes per class (instead of all 2867 training points) shrink inference from 2.2M to ~1e5 instructions/item — matching gbdt's accuracy at a fraction of knn's cost. Weights are pure tables (per-pixel float weights + uint8 prototypes), deterministic (linspace init, fixed iterations, no RNG). Tuning grid over (prototypes/class, k) uses only the last 20% of train.in. Falsifier: if tuning accuracy of the weighted condensed kNN stays below 0.975 on the tuning split (vs gbdt's ~0.98), the family does not transfer and should be dropped.
```
```python
"""label-miknn: mutual-information-weighted, prototype-condensed kNN for label tasks
with fixed-size byte items. Deterministic (no RNG: linspace k-means init, fixed iters).
Tuning grid over (prototypes/class, k) on the last 20% of train.in (file order),
then prototypes and MI weights are rebuilt on all of train.
weights.bin: int32 magic 0x4B4E4E31, q, d, k; float32 w[d]; uint8 protos[q][d]; uint8 plabels[q]."""
import json, struct, sys

import numpy as np

GRID = [(30, 1), (30, 3), (60, 3), (60, 5), (100, 3), (100, 5)]
ITERS = 30
W_FLOOR = 0.1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def mi_weights(X, y, C):
    d = X.shape[1]
    n = len(y)
    pv = np.zeros(256)
    pvc = np.zeros((C, 256))
    for c in range(C):
        m = y == c
        cnt = np.bincount(X[m].ravel(), minlength=256).astype(np.float64)
        pvc[c] = (cnt + 0.5) / (cnt.sum() + 128.0)
        pv += cnt
    pv = (pv + 0.5) / (n * d + 128.0)
    w = np.zeros(d)
    for c in range(C):
        pc = (y == c).sum() / n
        with np.errstate(divide="ignore", invalid="ignore"):
            w += pc * np.sum(pvc[c] * np.log(pvc[c] / pv), axis=1) * 0  # placeholder
    # per-pixel MI = sum_c pc * sum_v p(v|c) log(p(v|c)/p(v)); value axis maps to pixels below
    return w


def mi_weights_px(X, y, C):
    """MI between each pixel and the label, with Laplace smoothing."""
    n, d = X.shape
    pc = np.array([(y == c).sum() / n for c in range(C)]) + 1e-12
    pv = np.zeros((d, 256))
    pvc = np.zeros((C, d, 256))
    for c in range(C):
        m = y == c
        for j in range(d):
            cnt = np.bincount(X[m, j], minlength=256).astype(np.float64)
            pvc[c, j] = (cnt + 0.5) / (cnt.sum() + 128.0)
        pv += pvc[c] * pc[c]
    w = np.zeros(d)
    for c in range(C):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = pvc[c] * np.log(pvc[c] / pv)
        t[~np.isfinite(t)] = 0.0
        w += pc[c] * t.sum(axis=1)
    w = np.maximum(w, 0.0)
    w = w / (w.mean() or 1.0)
    return np.maximum(w, W_FLOOR).astype(np.float64)


def wdist(A, B, w, chunk=256):
    out = np.empty((len(A), len(B)))
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        out[s:s + chunk] = ((a[:, None, :] - B[None, :, :]) ** 2 * w).sum(axis=2)
    return out


def kmeans(Xc, p, w):
    n = len(Xc)
    if n <= p:
        return Xc.astype(np.float64).copy()
    idx = np.unique(np.linspace(0, n - 1, p).round().astype(int))
    P = Xc[idx].astype(np.float64)
    for _ in range(ITERS):
        a = wdist(Xc, P, w).argmin(axis=1)
        newP = P.copy()
        for j in range(len(P)):
            m = a == j
            if m.any():
                newP[j] = Xc[m].mean(axis=0)
        if np.allclose(newP, P):
            P = newP
            break
        P = newP
    return P


def build(X, y, C, pcls, w):
    P, L = [], []
    for c in range(C):
        Xc = X[y == c].astype(np.float64)
        if len(Xc) == 0:
            continue
        P.append(kmeans(Xc, pcls, w))
        L.append(np.full(len(P[-1]), c, dtype=np.uint8))
    return np.concatenate(P), np.concatenate(L)


def knn_predict(D, L, k, C):
    k = min(k, len(L))
    nn = np.argpartition(D, k - 1, axis=1)[:, :k]
    out = np.empty(len(D), dtype=np.int64)
    for i in range(len(D)):
        order = np.argsort(D[i, nn[i]], kind="stable")
        lab = L[nn[i]][order].astype(np.int64)
        cnt = np.bincount(lab, minlength=C)
        m = cnt.max()
        cands = np.flatnonzero(cnt == m)
        out[i] = cands[0] if len(cands) == 1 else lab[0]
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = len(y)
    ntun = n - (4 * n) // 5
    Xtr, ytr, Xtun, ytun = X[:-ntun], y[:-ntun], X[-ntun:], y[-ntun:]

    best, best_cfg = -1.0, None
    for pcls, k in GRID:
        w = mi_weights_px(Xtr, ytr, C)
        P, L = build(Xtr, ytr, C, pcls, w)
        acc = (knn_predict(wdist(Xtun.astype(np.float64), P, w), L, k, C) == ytun).mean()
        if acc > best + 1e-12 or (acc == best and best_cfg and pcls < best_cfg[0]):
            best, best_cfg = acc, (pcls, k)

    pcls, k = best_cfg
    w = mi_weights_px(X, y, C)
    P, L = build(X, y, C, pcls, w)
    Pq = np.clip(np.round(P), 0, 255).astype(np.uint8)

    out = struct.pack("<4i", 0x4B4E4E31, len(P), d, k)
    out += w.astype("<f4").tobytes()
    out += Pq.tobytes()
    out += L.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-miknn: MI-weighted prototype-condensed kNN. ./infer weights.bin in.rec N
 * weights: int32 magic 0x4B4E4E31, q, d, k; float32 w[d]; uint8 protos[q][d]; uint8 plabels[q].
 * Per item: weighted squared distance to every prototype, k nearest, majority vote
 * (ties resolved toward the nearest prototype). Output: one byte, the class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXK 32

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
    if (nw < 16 || memcmp(wb, "KNN1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t q, d, k;
    memcpy(&q, wb + 4, 4); memcpy(&d, wb + 8, 4); memcpy(&k, wb + 12, 4);
    if (q < 1 || d < 1 || d > 65536 || k < 1 || k > MAXK ||
        k > q ||
        nw != 16L + 4L * d + (long)q * d + q) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w = (const float *)(wb + 16);
    const unsigned char *P = wb + 16 + 4L * d;
    const unsigned char *L = P + (long)q * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *bd = malloc(sizeof(double) * k);
    unsigned char *bl = malloc(k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int t = 0; t < k; t++) { bd[t] = 1e300; bl[t] = 0; }
        for (int p = 0; p < q; p++) {
            const unsigned char *pr = P + (long)p * d;
            double dist = 0.0;
            for (int j = 0; j < d; j++) {
                double diff = (double)xi[j] - (double)pr[j];
                dist += (double)w[j] * diff * diff;
            }
            if (dist < bd[k - 1]) {
                int t = k - 1;
                while (t > 0 && bd[t - 1] > dist) { bd[t] = bd[t - 1]; bl[t] = bl[t - 1]; t--; }
                bd[t] = dist; bl[t] = L[p];
            }
        }
        int cnt[256] = {0};
        int bestc = bl[0], bestn = -1;
        for (int t = 0; t < k; t++) cnt[bl[t]]++;
        for (int c = 0; c < 256; c++)
            if (cnt[c] > bestn) { bestn = cnt[c]; bestc = c; }
        unsigned char out = (unsigned char)bestc;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```