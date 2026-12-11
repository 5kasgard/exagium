```hypothesis
Prototype-based LVQ classifier with 3 learned prototypes per class (30 total). On 8x8 digits, local pixel
correlations create non-linear boundaries that logistic regression misses; prototypes model this with minimal
compute (30×64 distance ops). Expect >96.5% dev accuracy at ~6k Ir/item. If dev accuracy ≤96.2%, the
approach lacks capacity for this task.
```
```python
"""label-proto: LVQ prototype classifier for fixed-size byte inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy only. Per-pixel z-score, 3 k-means++ prototypes/class, 5 LVQ epochs.
Weights: magic 0x50524F54, d, C, P, mean[d], std[d], proto[P][d] (float32), proto_class[P] (uint8)."""
import json, math, struct, sys

import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
KMEANS_ITERS = 10
LVQ_EPOCHS = 5
LVQ_ALPHA_START = 0.1
LVQ_ALPHA_END = 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_plusplus(X, k, rng):
    """Deterministic k-means++ initialization."""
    n, d = X.shape
    cents = np.empty((k, d), np.float32)
    cents[0] = X[rng.integers(n)]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - cents[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = X[rng.choice(n, p=probs)]
    return cents


def kmeans(X, k, iters, rng):
    cents = kmeans_plusplus(X, k, rng)
    for _ in range(iters):
        dist2 = np.sum((X[:, None] - cents) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        for j in range(k):
            mask = assign == j
            if mask.any():
                new_cents[j] = X[mask].mean(axis=0)
                counts[j] = mask.sum()
            else:
                new_cents[j] = cents[j]
        if np.allclose(cents, new_cents):
            break
        cents = new_cents
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # per-pixel z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Zn = ((X - mu) / sd).astype(np.float32)

    # initial prototypes: k-means per class
    protos, pclass = [], []
    for c in range(C):
        Xc = Zn[y == c]
        if len(Xc) == 0:
            continue
        k = min(PROTOS_PER_CLASS, len(Xc))
        cents = kmeans(Xc, k, KMEANS_ITERS, rng)
        protos.append(cents)
        pclass.extend([c] * k)
    protos = np.vstack(protos).astype(np.float32)
    pclass = np.array(pclass, np.uint8)
    P = protos.shape[0]

    # LVQ fine-tuning
    order = np.arange(len(Zn))
    for epoch in range(LVQ_EPOCHS):
        rng.shuffle(order)
        alpha = LVQ_ALPHA_START * (LVQ_ALPHA_END / LVQ_ALPHA_START) ** (epoch / max(1, LVQ_EPOCHS - 1))
        for idx in order:
            z, yi = Zn[idx], y[idx]
            dist2 = np.sum((protos - z) ** 2, axis=1)
            j = int(np.argmin(dist2))
            if pclass[j] == yi:
                protos[j] += alpha * (z - protos[j])
            else:
                protos[j] -= alpha * (z - protos[j])

    # pack weights
    magic = 0x50524F54  # "PROT"
    out = struct.pack("<4i", magic, d, C, P)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += pclass.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Nearest prototype (squared Euclidean) in z-scored space. Output: 1-byte class per record. */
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
    int d = (int)hd[1], C = (int)hd[2], P = (int)hd[3];
    if (d <= 0 || C <= 0 || C > 256 || P <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 2L * d * 4 + (long)P * d * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *protos = sd + d;
    const unsigned char *pclass = (const unsigned char *)(protos + (long)P * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zn = malloc(d * sizeof(float));
    float *dist2 = malloc(P * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) zn[j] = (xi[j] - mu[j]) / sd[j];
        for (int p = 0; p < P; p++) {
            float sum = 0.0f;
            const float *pr = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = zn[j] - pr[j];
                sum += diff * diff;
            }
            dist2[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < P; p++) if (dist2[p] < dist2[best_p]) best_p = p;
        unsigned char pred = pclass[best_p];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```