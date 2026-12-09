```hypothesis
Family: label-proto (prototype-based nearest-centroid classifier).
Why: Optdigits has 64 ordinal pixel features (0-16) and 10 classes; class-conditional densities are multi-modal (different writing styles per digit). A small set of learned prototypes per class captures non-linear boundaries better than a single linear separator, while inference remains a few hundred distance computations (far cheaper than k-NN). Prototypes are found by per-class k-means with a fixed seed for determinism.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-mlp16 (~9k Ir/item), the family does not justify its complexity.
```
```python
"""label-proto: prototype-based nearest-centroid classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Trains per-class k-means prototypes; number of prototypes per class (P) tuned on last 20% of train.in.
Exports: magic 0x50524F54, d, C, P; then float32 prototypes[C*P][d] and uint8 proto_class[C*P]."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_ITER = 100
P_CANDIDATES = [1, 2, 3, 4, 5, 6, 8, 10]  # prototypes per class to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_per_class(X, y, C, P, rng):
    """Return prototypes [C*P, d] and proto_class [C*P]."""
    d = X.shape[1]
    protos = np.zeros((C * P, d), dtype=np.float32)
    pcls = np.zeros(C * P, dtype=np.uint8)
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        n_c = Xc.shape[0]
        if n_c == 0:
            # No samples for this class; fill with zeros
            protos[c * P:(c + 1) * P] = 0.0
            pcls[c * P:(c + 1) * P] = c
            continue
        # Deterministic initialization: shuffle indices with fixed seed per class
        idx = rng.permutation(n_c)[:P]
        cents = Xc[idx].copy()
        for _ in range(MAX_ITER):
            # Assign
            diff = Xc[:, None, :] - cents[None, :, :]
            dist2 = (diff * diff).sum(axis=2)
            assign = dist2.argmin(axis=1)
            # Update
            new_cents = np.zeros_like(cents)
            counts = np.zeros(P, dtype=np.int32)
            for i in range(n_c):
                a = assign[i]
                new_cents[a] += Xc[i]
                counts[a] += 1
            for p in range(P):
                if counts[p] > 0:
                    new_cents[p] /= counts[p]
                else:
                    # Re-initialize empty cluster to a random point
                    new_cents[p] = Xc[rng.integers(n_c)]
            if np.allclose(cents, new_cents):
                cents = new_cents
                break
            cents = new_cents
        protos[c * P:(c + 1) * P] = cents
        pcls[c * P:(c + 1) * P] = c
    return protos, pcls


def accuracy_on_split(X, y, protos, pcls):
    # X: [n, d] float32, y: [n] int64
    # Compute distances to all prototypes
    n = X.shape[0]
    if protos.shape[0] == 0:
        return 0.0
    diff = X[:, None, :] - protos[None, :, :]  # [n, nproto, d]
    dist2 = (diff * diff).sum(axis=2)  # [n, nproto]
    nearest = dist2.argmin(axis=1)
    pred = pcls[nearest]
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_all.shape[0]

    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    X_train_f = X_train.astype(np.float32)
    X_tune_f = X_tune.astype(np.float32)

    rng = np.random.default_rng(SEED)
    best_P = 1
    best_acc = -1.0

    for P in P_CANDIDATES:
        protos, pcls = kmeans_per_class(X_train_f, y_train, C, P, rng)
        acc = accuracy_on_split(X_tune_f, y_tune, protos, pcls)
        if acc > best_acc:
            best_acc = acc
            best_P = P

    # Retrain on all data with best_P
    rng = np.random.default_rng(SEED)  # Reset seed for determinism
    X_all_f = X_all.astype(np.float32)
    protos, pcls = kmeans_per_class(X_all_f, y_all, C, best_P, rng)

    # Write weights: magic, d, C, P; then prototypes [C*P, d] float32 LE; then proto_class [C*P] uint8
    nproto = C * best_P
    out = struct.pack("<4i", 0x50524F54, d, C, best_P)
    out += protos.astype("<f4").tobytes()
    out += pcls.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class index.
 * Weights format: magic 0x50524F54, int32 d, C, P; float32 protos[C*P][d] (LE); uint8 proto_class[C*P]. */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    long nproto = (long)C * P;
    if (d <= 0 || C <= 0 || P <= 0 || nproto <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + (long)nproto * d * 4 + nproto;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_class = (const unsigned char *)(protos + (long)nproto * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *diff = malloc(sizeof(float) * d);
    float *dist2 = malloc(sizeof(float) * nproto);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute squared distances to all prototypes
        for (long p = 0; p < nproto; p++) {
            const float *pr = protos + p * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float delta = (float)xi[j] - pr[j];
                sum += delta * delta;
            }
            dist2[p] = sum;
        }

        // Find nearest
        long best_p = 0;
        float best_d = dist2[0];
        for (long p = 1; p < nproto; p++) {
            if (dist2[p] < best_d) {
                best_d = dist2[p];
                best_p = p;
            }
        }
        unsigned char pred = proto_class[best_p];
        put_rec(stdout, &pred, 1);
    }

    free(diff);
    free(dist2);
    return 0;
}
```