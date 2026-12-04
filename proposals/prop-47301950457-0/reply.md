```hypothesis
Family: label-proto (prototype-based nearest-centroid classifier). Each class is represented by P prototypes learned via k-means per class (fixed seed). Inference computes squared L2 distance to all C×P prototypes and picks the nearest; extremely fast (no matrix multiplies). On optdigits' 64 ordinal pixels 0..16, class-conditional clusters are tight; 10 prototypes/class (100 total) should exceed label-linear's 0.9613 at lower Ir/item. Failure: dev accuracy ≤ 0.9613 or Ir/item ≥ 5000.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_ITER = 30
P_GRID = [5, 8, 10, 12, 15]  # prototypes per class


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(Xc, P, rng):
    """Xc: (n, d) uint8. Return (P, d) float32 centroids."""
    n, d = Xc.shape
    if n <= P:
        return Xc.astype(np.float32)
    idx = rng.choice(n, P, replace=False)
    cents = Xc[idx].astype(np.float32)
    for _ in range(MAX_ITER):
        # distances: (n, P)
        diff = Xc[:, None, :] - cents[None, :, :]
        dist = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(P, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += Xc[i]
            counts[c] += 1
        for c in range(P):
            if counts[c] > 0:
                new_cents[c] /= counts[c]
            else:
                new_cents[c] = Xc[rng.integers(n)]
        if np.allclose(cents, new_cents):
            break
        cents = new_cents
    return cents


def evaluate_protos(X, y, protos, C, P):
    """Return accuracy using current prototypes."""
    n, d = X.shape
    # protos: (C, P, d) float32
    correct = 0
    for i in range(n):
        xi = X[i].astype(np.float32)
        best_dist = 1e18
        best_cls = 0
        for c in range(C):
            for p in range(P):
                diff = xi - protos[c, p]
                dist = np.sum(diff * diff)
                if dist < best_dist:
                    best_dist = dist
                    best_cls = c
        if best_cls == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_P = P_GRID[0]
    best_acc = -1.0

    for P in P_GRID:
        protos = np.zeros((C, P, d), dtype=np.float32)
        for c in range(C):
            Xc = X_tr[y_tr == c]
            protos[c] = kmeans_class(Xc, P, rng)
        acc = evaluate_protos(X_va, y_va, protos, C, P)
        if acc > best_acc:
            best_acc = acc
            best_P = P

    # Retrain on all data with best_P
    P = best_P
    protos = np.zeros((C, P, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c]
        protos[c] = kmeans_class(Xc, P, rng)

    # Write weights: magic, d, P, C, then protos as float32 (C*P*d)
    magic = 0x544F5250  # "PROT"
    out = struct.pack("<4i", magic, d, P, C)
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (C < 1 || C > 256 || P < 1 || d != 64 || nw != 16 + 4L * C * P * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);  // [C][P][d]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *diff = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        uint32_t best_dist = 0xFFFFFFFF;
        unsigned char best_cls = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < P; p++) {
                const float *pc = protos + ((long)c * P + p) * d;
                uint32_t dist = 0;
                for (int j = 0; j < d; j++) {
                    float delta = xi[j] - pc[j];
                    dist += (uint32_t)(delta * delta + 0.5f);
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_cls = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```