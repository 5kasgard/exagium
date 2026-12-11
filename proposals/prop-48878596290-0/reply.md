```hypothesis
Prototype-based LVQ classifier with per-class k-means initialization (3 prototypes/class = 30 total). For 8x8 digit images, spatial prototypes capture local stroke patterns better than linear boundaries. Expect ~0.97 dev accuracy at ~6000 Ir/item (30×64 distance ops). Fails if prototypes overfit small classes or k-means initialization is unstable.
```
```python
"""LVQ prototype classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports: magic 0x4C565131, d, P, C; float32 proto[P][d]; uint8 proto_class[P]."""
import json, math, struct, sys

import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
LVQ_EPOCHS = 20
LVQ_LR0 = 0.3
LVQ_LR_DECAY = 0.95


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_per_class(X, y, C, k, rng):
    """Return (P, d) prototypes and (P,) class labels."""
    protos, pclasses = [], []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        # k-means++ init
        idx = rng.integers(len(Xc))
        cents = [Xc[idx].astype(np.float32)]
        for _ in range(1, k):
            dist2 = np.min(np.sum((Xc[:, None] - np.array(cents))**2, axis=2), axis=1)
            probs = dist2 / (dist2.sum() + 1e-12)
            idx = rng.choice(len(Xc), p=probs)
            cents.append(Xc[idx].astype(np.float32))
        # Lloyd iterations
        cents = np.array(cents)
        for _ in range(10):
            dist2 = np.sum((Xc[:, None] - cents)**2, axis=2)
            assign = np.argmin(dist2, axis=1)
            new_cents = np.zeros_like(cents)
            counts = np.zeros(k, dtype=int)
            for i, a in enumerate(assign):
                new_cents[a] += Xc[i]
                counts[a] += 1
            for j in range(k):
                if counts[j] > 0:
                    cents[j] = new_cents[j] / counts[j]
                else:
                    # reinit empty cluster
                    cents[j] = Xc[rng.integers(len(Xc))].astype(np.float32)
        protos.append(cents)
        pclasses.append(np.full(k, c, dtype=np.uint8))
    return np.vstack(protos), np.concatenate(pclasses)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Initialize prototypes
    protos, pclasses = kmeans_per_class(X, y, C, PROTOS_PER_CLASS, rng)
    P = len(protos)

    # LVQ1 training
    lr = LVQ_LR0
    n = len(X)
    for epoch in range(LVQ_EPOCHS):
        order = rng.permutation(n)
        for i in order:
            xi = X[i].astype(np.float32)
            yi = y[i]
            dist2 = np.sum((protos - xi)**2, axis=1)
            j = np.argmin(dist2)
            if pclasses[j] == yi:
                protos[j] += lr * (xi - protos[j])
            else:
                protos[j] -= lr * (xi - protos[j])
        lr *= LVQ_LR_DECAY

    # Export weights
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, P, C)
    out += protos.astype("<f4").tobytes()
    out += pclasses.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* LVQ prototype classifier: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class of nearest prototype. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (C < 1 || C > 256 || P < 1 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + (long)P * d * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *pclasses = (const unsigned char *)(protos + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *proto = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = pclasses[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```