```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means centroids).
Why: Optdigits has low dimensionality (64) and moderate sample count (2867). A small set of prototypes per class (k=5) approximates 1-NN accuracy (~98%) with O(1) inference cost (50 prototypes * 64 dims). Beats label-linear (96.1%) and is faster than label-knn.
Failure signal: If dev accuracy < 96.5% or instructions/item > 10k, the prototype count or distance metric needs revision.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
K_CANDIDATES = [3, 5, 7, 10]   # prototypes per class
MAX_ITER = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_pp(X, k, rng):
    n, d = X.shape
    cents = np.empty((k, d), np.float32)
    idx = rng.integers(n)
    cents[0] = X[idx]
    dist2 = np.full(n, np.inf, np.float32)
    for i in range(1, k):
        d2 = ((X - cents[i-1])**2).sum(1)
        np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[i] = X[idx]
    return cents

def kmeans(X, k, rng, max_iter=MAX_ITER):
    cents = kmeans_pp(X, k, rng)
    for _ in range(max_iter):
        diff = X[:, None, :] - cents[None, :, :]
        dist2 = (diff**2).sum(2)
        assign = dist2.argmin(1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        for i in range(k):
            mask = (assign == i)
            if mask.any():
                new_cents[i] = X[mask].mean(0)
                counts[i] = mask.sum()
        if counts.min() == 0:
            empty = np.where(counts == 0)[0]
            for e in empty:
                new_cents[e] = X[rng.integers(n)]
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents.astype(np.float32)

def evaluate(protos, proto_classes, X, y):
    diff = X[:, None, :] - protos[None, :, :]
    dist2 = (diff**2).sum(2)
    pred = proto_classes[dist2.argmin(1)]
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    best_k, best_acc = K_CANDIDATES[0], -1.0
    for k in K_CANDIDATES:
        rng = np.random.default_rng(SEED + k)
        protos_list, classes_list = [], []
        for c in range(C):
            Xc = X_tr[y_tr == c].astype(np.float32)
            if len(Xc) == 0:
                continue
            cents = kmeans(Xc, k, rng)
            protos_list.append(cents)
            classes_list.append(np.full(k, c, dtype=np.uint8))
        protos = np.vstack(protos_list)
        pclass = np.concatenate(classes_list)
        acc = evaluate(protos, pclass, X_va.astype(np.float32), y_va)
        if acc > best_acc:
            best_acc, best_k = acc, k

    rng = np.random.default_rng(SEED + best_k)
    protos_list, classes_list = [], []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        cents = kmeans(Xc, best_k, rng)
        protos_list.append(cents)
        classes_list.append(np.full(best_k, c, dtype=np.uint8))
    protos = np.vstack(protos_list)
    pclass = np.concatenate(classes_list)

    magic = 0x50524F54  # 'PROT'
    nproto = protos.shape[0]
    out = struct.pack("<4i", magic, best_k, C, d)
    out += protos.astype("<f4").tobytes()
    out += pclass.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int k_per_class = hd[1], C = hd[2], d = hd[3];
    if (C < 1 || C > 256 || d != 64 || k_per_class < 1) { fprintf(stderr, "bad weights header\n"); return 3; }
    int nproto = C * k_per_class;
    long expected = 16L + (long)nproto * d * 4 + nproto;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *pclass = (const unsigned char *)protos + (long)nproto * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) buf[j] = (float)xi[j];
        float best_dist = 1e30f; int best_cls = 0;
        for (int p = 0; p < nproto; p++) {
            const float *cent = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = buf[j] - cent[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_cls = pclass[p];
            }
        }
        unsigned char out = (unsigned char)best_cls;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```