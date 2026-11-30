```hypothesis
Prototype classifier (label-proto): learn 2 k-means prototypes per class in z-scored pixel space.
Scoring is linear in the encoded pixels (||x-p||^2 = const - 2x·p + ||p||^2), so inference uses the same
per-byte lookup tables as label-linear but with 20 outputs followed by max-pooling over each class's
prototypes. Expects >0.97 dev accuracy (beats label-linear's 0.961) at ~2× its instruction cost.
Failure: accuracy ≤0.965 or Ir/item >15,000.
```

```python
"""label-proto: prototype classifier with per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
PROTOS_PER_CLASS = 2
KMEANS_ITERS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng):
    """Lloyd's algorithm with k-means++ init. X: (n, d) float32."""
    n, d = X.shape
    cents = np.empty((k, d), np.float32)
    # k-means++
    cents[0] = X[rng.integers(n)]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - cents[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = X[rng.choice(n, p=probs)]
    # Lloyd
    for _ in range(KMEANS_ITERS):
        dist2 = np.sum((X[:, None] - cents) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        for c in range(k):
            mask = assign == c
            if mask.any():
                new_cents[c] = X[mask].mean(axis=0)
                counts[c] = mask.sum()
            else:
                new_cents[c] = cents[c]
        if np.allclose(cents, new_cents):
            break
        cents = new_cents
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-pixel z-scoring (same as label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = ((X.astype(np.float32) - mu) / sd)

    # learn prototypes per class
    prototypes = []  # list of (class_id, proto_vec)
    for c in range(C):
        Xc = Xz[y == c]
        if len(Xc) == 0:
            continue
        cents = kmeans(Xz[y == c], PROTOS_PER_CLASS, rng)
        for p in cents:
            prototypes.append((c, p.astype(np.float32)))

    P = len(prototypes)
    proto_class = np.array([pc for pc, _ in prototypes], dtype=np.uint8)
    proto_vecs = np.stack([pv for _, pv in prototypes], axis=0)  # (P, d)

    # weights for linear scoring: score_p = x·w_p + b_p where w_p = proto_vec, b_p = -0.5||proto_vec||^2
    W = proto_vecs  # (P, d)
    bias = -0.5 * np.sum(W * W, axis=1).astype(np.float32)  # (P,)

    # Build lookup tables T[d][256][P]: contribution of pixel value v at position j to prototype p
    # T[j, v, p] = ((v - mu_j)/sd_j) * W[p, j]
    T = np.empty((d, 256, P), dtype=np.float32)
    for j in range(d):
        scaled = ((np.arange(256, dtype=np.float32) - mu[j]) / sd[j])[:, None]  # (256, 1)
        T[j] = scaled * W[:, j][None, :]  # (256, P)

    # Pack weights.bin
    # Magic 'PROT' = 0x544F5250 little-endian
    magic = 0x544F5250
    header = struct.pack("<4i", magic, d, P, C)
    out = bytearray()
    out += header
    out += proto_class.tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += T.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Prototype classifier with per-byte lookup tables and max-pooling per class. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x544F5250) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || C != 10 || P <= 0 || P > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t offset = 16;
    if (nw < offset + P) { fprintf(stderr, "truncated weights\n"); return 3; }
    const unsigned char *proto_class = wb + offset; offset += P;
    if (nw < offset + 2L * d * 4) { fprintf(stderr, "truncated weights\n"); return 3; }
    const float *mu = (const float *)(wb + offset); offset += d * 4;
    const float *sd = (const float *)(wb + offset); offset += d * 4;
    long T_bytes = (long)d * 256 * P * 4;
    if (nw < offset + T_bytes + P * 4) { fprintf(stderr, "truncated weights\n"); return 3; }
    const float *T = (const float *)(wb + offset); offset += T_bytes;
    const float *bias = (const float *)(wb + offset);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * P);
    float *class_scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute prototype scores: bias + sum_j T[j, xi[j], p]
        memcpy(scores, bias, P * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * P;
            for (int p = 0; p < P; p++) scores[p] += tj[p];
        }

        // max-pool per class
        for (int c = 0; c < C; c++) class_scores[c] = -INFINITY;
        for (int p = 0; p < P; p++) {
            int c = proto_class[p];
            if (scores[p] > class_scores[c]) class_scores[c] = scores[p];
        }

        // argmax over classes
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (class_scores[c] > class_scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```