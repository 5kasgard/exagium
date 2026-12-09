```hypothesis
Family: label-lvq (Learning Vector Quantization). 
Why: Optdigits 8x8 pixel grids have spatial structure that linear models miss; LVQ learns a small set of per-class prototypes (typically 3–8 per digit) capturing non-linear boundaries with O(P·d) inference cost (P≈50, d=64), far cheaper than k-NN or GBDT. 
Failure signal: If dev accuracy ≤ 0.962 (label-linear) or instructions/item > 10k, the family does not justify its complexity.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Tunes prototypes-per-class on last 20% of train,
then trains on all data. Exports: magic 0x4C565131, d, C, P; float32 prototypes[P][d]; uint8 proto_class[P]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR0 = 0.1
EPOCHS = 50
PROTO_CANDIDATES = list(range(1, 11))  # prototypes per class to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lvq_train(X, y, C, protos_per_class, rng):
    """Train LVQ1, return prototypes (P, d) and proto_class (P,)."""
    d = X.shape[1]
    P = protos_per_class * C
    # Initialize: for each class, pick protos_per_class random samples
    protos = np.zeros((P, d), np.float32)
    proto_class = np.zeros(P, np.uint8)
    idx = 0
    for c in range(C):
        class_mask = (y == c)
        class_X = X[class_mask]
        if len(class_X) == 0:
            continue
        chosen = rng.choice(len(class_X), size=protos_per_class, replace=False)
        protos[idx:idx + protos_per_class] = class_X[chosen].astype(np.float32)
        proto_class[idx:idx + protos_per_class] = c
        idx += protos_per_class
    # Training
    n = X.shape[0]
    for epoch in range(EPOCHS):
        lr = LR0 * (1.0 - epoch / EPOCHS)
        order = rng.permutation(n)
        for i in order:
            x = X[i].astype(np.float32)
            label = y[i]
            # Find nearest prototype (squared Euclidean)
            diff = protos - x
            dists = np.sum(diff * diff, axis=1)
            best = int(np.argmin(dists))
            if proto_class[best] == label:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])
    return protos, proto_class


def lvq_predict(X, protos, proto_class):
    """Return predicted class for each row of X."""
    # X: (n, d), protos: (P, d)
    # Compute all pairwise squared distances: (n, P)
    # Use broadcasting carefully to avoid OOM; loop over X in chunks
    n = X.shape[0]
    preds = np.zeros(n, np.uint8)
    CHUNK = 1024
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        chunk = X[start:end].astype(np.float32)  # (m, d)
        # (m, 1, d) - (1, P, d) -> (m, P, d)
        diff = chunk[:, None, :] - protos[None, :, :]
        dists = np.sum(diff * diff, axis=2)  # (m, P)
        best = np.argmin(dists, axis=1)
        preds[start:end] = proto_class[best]
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_all.shape[0]
    rng = np.random.default_rng(SEED)

    # Tuning split: last 20%
    split = int(n * 0.8)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    best_acc = -1.0
    best_protos = None
    best_proto_class = None

    for ppc in PROTO_CANDIDATES:
        protos, proto_class = lvq_train(X_train, y_train, C, ppc, rng)
        pred = lvq_predict(X_tune, protos, proto_class)
        acc = np.mean(pred == y_tune)
        if acc > best_acc:
            best_acc = acc
            best_protos = protos
            best_proto_class = proto_class

    # Retrain on full data with best ppc
    best_ppc = best_protos.shape[0] // C
    best_protos, best_proto_class = lvq_train(X_all, y_all, C, best_ppc, rng)
    P = best_protos.shape[0]

    # Write weights.bin
    # magic, d, C, P
    out = struct.pack("<4i", 0x4C565131, d, C, P)
    out += best_protos.astype("<f4").tobytes()
    out += best_proto_class.astype("<B").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format: magic 0x4C565131, int32 d, C, P; float32 protos[P][d]; uint8 proto_class[P]. */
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
    int d = hd[1], C = hd[2], P = hd[3];
    if (d != 64 || C != 10 || P <= 0 || P > 1000) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)P * d * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_class = (const unsigned char *)(protos + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            const float *w = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - w[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```