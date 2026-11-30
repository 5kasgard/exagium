```hypothesis
Family: label-prototype (nearest centroid per class with k-means). Optdigits classes are multi-modal (different writing styles per digit); prototypes capture this non-linearly while staying fast. We tune prototypes-per-class K on the last 20% of train, then retrain on all data. Expect ~97% dev accuracy (beating label-linear's 96.1%) at ~2K Ir/item (below label-linear's 5K). If dev accuracy ≤96.1%, the hypothesis fails.
```
```python
"""label-prototype: nearest-centroid classifier with k-means prototypes per class.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x50524F54, d, C, K, then K*C prototypes (uint8[d]), then K*C class labels (uint8)."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CANDIDATES = [1, 2, 3, 4, 5, 6, 8, 10]
MAX_ITER = 100
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(Xc, K, rng):
    """Xc: (n_c, d) uint8. Return (K, d) float32 centroids."""
    n, d = Xc.shape
    if n <= K:
        cents = Xc.astype(np.float32)
        if n < K:
            cents = np.vstack([cents, rng.uniform(0, 16, (K - n, d)).astype(np.float32)])
        return cents
    idx = rng.choice(n, K, replace=False)
    cents = Xc[idx].astype(np.float32)
    for _ in range(MAX_ITER):
        diff = Xc[:, None, :] - cents[None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        assign = dist2.argmin(axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += Xc[i]
            counts[c] += 1
        for k in range(K):
            if counts[k]:
                new_cents[k] /= counts[k]
            else:
                new_cents[k] = rng.uniform(0, 16, d)
        if np.max(np.abs(new_cents - cents)) < TOL:
            cents = new_cents
            break
        cents = new_cents
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # tuning split: last 20%
    n_tune = n // 5
    idx_all = np.arange(n)
    idx_train = idx_all[:-n_tune]
    idx_tune = idx_all[-n_tune:]
    X_tr, y_tr = X[idx_train], y[idx_train]
    X_tu, y_tu = X[idx_tune], y[idx_tune]

    best_K, best_acc = 1, -1.0
    for K in K_CANDIDATES:
        # train prototypes on train split
        protos = []
        prot_labels = []
        for c in range(C):
            Xc = X_tr[y_tr == c]
            if len(Xc) == 0:
                cents = rng.uniform(0, 16, (K, d)).astype(np.float32)
            else:
                cents = kmeans_class(Xc, K, rng)
            protos.append(cents)
            prot_labels.extend([c] * K)
        protos = np.vstack(protos).astype(np.float32)  # (K*C, d)
        prot_labels = np.array(prot_labels, dtype=np.uint8)

        # evaluate on tuning split
        correct = 0
        for i in range(len(X_tu)):
            xi = X_tu[i].astype(np.float32)
            dist2 = ((protos - xi) ** 2).sum(axis=1)
            pred = prot_labels[dist2.argmin()]
            if pred == y_tu[i]:
                correct += 1
        acc = correct / len(X_tu)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on all data with best_K
    K = best_K
    protos = []
    prot_labels = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            cents = rng.uniform(0, 16, (K, d)).astype(np.float32)
        else:
            cents = kmeans_class(Xc, K, rng)
        protos.append(cents)
        prot_labels.extend([c] * K)
    protos = np.vstack(protos)  # (K*C, d) float32
    prot_labels = np.array(prot_labels, dtype=np.uint8)

    # quantize prototypes to uint8 for storage (round)
    protos_u8 = np.clip(np.round(protos), 0, 255).astype(np.uint8)

    # write weights
    magic = 0x50524F54  # 'PROT'
    KC = K * C
    out = struct.pack("<5i", magic, d, C, K, KC)
    out += protos_u8.tobytes()
    out += prot_labels.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-prototype: nearest centroid classifier. ./infer weights.bin in.rec N */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], KC = hd[4];
    if (d != 64 || C != 10 || K < 1 || KC != K * C) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 20L + (long)KC * d + KC;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *protos = (const unsigned char *)(hd + 5);
    const unsigned char *prot_labels = protos + (long)KC * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int best_proto = 0;
        int best_dist = 255 * 255 * d + 1;
        for (int p = 0; p < KC; p++) {
            const unsigned char *cent = protos + (long)p * d;
            int dist = 0;
            for (int j = 0; j < d; j++) {
                int diff = xi[j] - cent[j];
                dist += diff * diff;
                if (dist >= best_dist) break; /* early exit */
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        unsigned char pred = prot_labels[best_proto];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```