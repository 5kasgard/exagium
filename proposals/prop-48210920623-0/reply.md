```hypothesis
Family: label-lvq (Learning Vector Quantization). Optdigits has only 64 ordinal features (0–16) where spatial adjacency matters; LVQ learns a small set of prototype vectors per class that capture typical digit shapes, giving non-linear decision boundaries with pure distance-based inference. A grid search over prototypes-per-class (1–4) on the tuning split (last 20% of train) should find a sweet spot near 2–3 prototypes/class (20–30 total), yielding ~97% dev accuracy at ~3000–4000 Ir/item (below label-linear's 5058). Failure: dev accuracy ≤ 96.1% or Ir/item ≥ 5100.
```

```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal bytes as z-scored floats. Trains LVQ1 with per-class prototypes.
Grid-searches K ∈ {1,2,3,4} prototypes/class on tuning split (last 20%), then
retrains on all data. Exports: magic 0x4C565131, d, C, K, P=K*C; then for each
prototype: int32 class, float32[d] vector."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_INIT, LR_DECAY, EPOCHS = 0.3, 0.995, 30
K_GRID = [1, 2, 3, 4]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_encode(X, types):
    """Return (X_enc, means, stds) where X_enc is float32 [n, d] z-scored per feature."""
    n, d = X.shape
    means = np.zeros(d, np.float32)
    stds = np.ones(d, np.float32)
    X_enc = np.zeros((n, d), np.float32)
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float32)
        if t == "ordinal":
            mu = v.mean()
            sd = v.std()
            if sd == 0:
                sd = 1.0
            means[j] = mu
            stds[j] = sd
            X_enc[:, j] = (v - mu) / sd
        else:
            # categorical: not expected for optdigits, but handle anyway
            vals = np.unique(v)
            # one-hot would expand dims; fallback: ordinal coding
            mu = v.mean()
            sd = v.std() or 1.0
            means[j] = mu
            stds[j] = sd
            X_enc[:, j] = (v - mu) / sd
    return X_enc, means, stds


def lvq_train(X, y, C, K, rng, epochs=EPOCHS, lr_init=LR_INIT, lr_decay=LR_DECAY):
    """LVQ1: returns prototypes [P, d], proto_classes [P]."""
    n, d = X.shape
    P = K * C
    # Initialize: for each class, pick K random samples from that class
    prototypes = np.zeros((P, d), np.float32)
    proto_classes = np.zeros(P, np.int32)
    p_idx = 0
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(K, len(idx)), replace=False)
        for ii in chosen:
            prototypes[p_idx] = X[ii]
            proto_classes[p_idx] = c
            p_idx += 1
        # if fewer than K samples, duplicate last
        while p_idx % K != 0 and p_idx < (c + 1) * K:
            prototypes[p_idx] = prototypes[p_idx - 1]
            proto_classes[p_idx] = c
            p_idx += 1
    P = p_idx  # actual number (in case some classes have <K samples)
    lr = lr_init
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            yi = y[i]
            # find nearest prototype
            diff = prototypes[:P] - x
            dist2 = np.sum(diff * diff, axis=1)
            best = np.argmin(dist2)
            c_best = proto_classes[best]
            if c_best == yi:
                prototypes[best] += lr * (x - prototypes[best])
            else:
                prototypes[best] -= lr * (x - prototypes[best])
        lr *= lr_decay
    return prototypes[:P], proto_classes[:P]


def evaluate(X, y, prototypes, proto_classes):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        diff = prototypes - X[i]
        dist2 = np.sum(diff * diff, axis=1)
        best = np.argmin(dist2)
        if proto_classes[best] == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Encode once
    X_enc, means, stds = zscore_encode(X_bytes, types)

    # Tuning split: last 20% in file order
    n = X_enc.shape[0]
    split = int(n * 0.8)
    X_tr, X_tune = X_enc[:split], X_enc[split:]
    y_tr, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_K, best_acc = 1, -1.0
    best_protos, best_pclasses = None, None

    for K in K_GRID:
        protos, pclasses = lvq_train(X_tr, y_tr, C, K, np.random.default_rng(SEED))
        acc = evaluate(X_tune, y_tune, protos, pclasses)
        if acc > best_acc:
            best_acc = acc
            best_K = K
            best_protos = protos.copy()
            best_pclasses = pclasses.copy()

    # Retrain on all data with best_K
    rng = np.random.default_rng(SEED)
    final_protos, final_pclasses = lvq_train(X_enc, y, C, best_K, rng)
    P = final_protos.shape[0]

    # Pack weights: magic, d, C, K, P; then for each prototype: int32 class, float32[d] vector
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<5i", magic, d, C, best_K, P)
    for i in range(P):
        out += struct.pack("<i", int(final_pclasses[i]))
        out += final_protos[i].astype("<f4").tobytes()
    # Also store means/stds for encoding at inference (d floats each)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts 0..16). Output: one byte class index.
 * Weights format: int32 magic(0x4C565131), d, C, K, P; then P times (int32 class, float32[d] proto);
 * then float32[d] means, float32[d] stds. All little-endian. */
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
    if (nw < 20 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], P = hd[4];
    if (d <= 0 || C <= 0 || C > 256 || K <= 0 || P <= 0 || P > 1000) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 20L + (long)P * (4 + 4L * d) + 2L * 4L * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *proto = (const float *)(hd + 5);
    const int32_t *pclass = (const int32_t *)hd;  // we'll index properly below
    /* Layout after header: for each prototype: int32 class, then float32[d] vector.
     * So prototype i class is at hd[5 + i*(1+d)], vector at hd[5 + i*(1+d) + 1]. */
    const int32_t *proto_class = (const int32_t *)(hd + 5);
    const float *proto_vec = (const float *)(hd + 5 + P);  // but this skips only P ints, need P*(1+d)
    /* Better: compute base pointers carefully. */
    const unsigned char *base = (const unsigned char *)(hd + 5);
    const int32_t *pcls = (const int32_t *)base;
    const float *pvec = (const float *)(base + (long)P * 4);
    const float *means = (const float *)(base + (long)P * 4 + (long)P * d * 4);
    const float *stds = means + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_enc = malloc(sizeof(float) * d);
    float *dists = malloc(sizeof(float) * P);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score encode
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float sd = stds[j];
            x_enc[j] = (v - means[j]) / (sd != 0.0f ? sd : 1.0f);
        }
        // compute squared distances
        for (int p = 0; p < P; p++) {
            const float *pv = pvec + (long)p * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = x_enc[j] - pv[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        // argmin
        int best_p = 0;
        for (int p = 1; p < P; p++) if (dists[p] < dists[best_p]) best_p = p;
        unsigned char best_c = (unsigned char)pcls[best_p];
        put_rec(stdout, &best_c, 1);
    }
    return 0;
}
```