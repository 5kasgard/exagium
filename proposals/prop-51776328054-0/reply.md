```hypothesis
Family: label-ctxmix — a discriminative hashed context mixer (maxent over byte-suffix features).
For each suffix length o = 1..16, the suffix bytes are hashed into a per-order bucket table; the class
score is the sum of the bucket's 65 float32 logits plus a bias — i.e. a log-linear model whose features
are "this exact suffix appears in this context", trained discriminatively with AdaGrad softmax loss.
Unlike count-based smoothing (Kneser-Ney), it optimizes log-loss on the actual next-char task and shares
statistical strength across contexts via hashing, so it should beat label-kn's 0.5157 while inference is
just 16 FNV hashes + ~1000 float adds (near label-linear cost, ~100x under label-kn).
Fails if dev accuracy stays below label-kn (bad capacity/smoothing trade-off) or if it matches only at
higher per-item cost; then discriminative suffix hashing is not enough on 24k items.
```

```python
"""label-ctxmix: discriminative hashed suffix-context mixer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: for each suffix length o=1..d, FNV-style hash of the last o bytes -> bucket in a per-order table;
score(c) = bias[c] + sum_o W_o[bucket_o(x), c]. Softmax + AdaGrad, L2 decay on touched rows only.
Weights: int32 magic 0x4C4D4358, d, C, O; int32 sizes[O]; float32 tables (concatenated, each sizes[o]*C);
float32 bias[C]. Determinism: no RNG, numpy add.at scatter, fixed order of updates."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x4C4D4358  # "LCMX"
SIZES = [1 << 8, 1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 16,
         1 << 17, 1 << 17, 1 << 17, 1 << 17, 1 << 16, 1 << 16,
         1 << 15, 1 << 15, 1 << 14, 1 << 13]  # per suffix length 1..16
LR, L2, EPS, BATCH, EPOCHS = 0.5, 1e-5, 1e-8, 128, 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def suffix_hashes(X):
    """X: (n,d) uint8 -> (n,d) int64 bucket ids for suffix lengths 1..d."""
    n, d = X.shape
    h = np.zeros(n, np.uint64)
    out = np.empty((n, d), np.int64)
    for o in range(1, d + 1):          # suffix of length o = last o bytes; hash left-to-right
        col = X[:, d - o].astype(np.uint64)
        h = (h ^ col) * np.uint64(16777619)
        h ^= h >> np.uint64(13)
        h *= np.uint64(0x5BD1E995)
        h ^= h >> np.uint64(15)
        out[:, o - 1] = (h % np.uint64(SIZES[o - 1])).astype(np.int64)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert len(SIZES) == d
    ids = suffix_hashes(X)                       # (n, d)
    offs = np.cumsum([0] + SIZES)                # row offsets
    total = offs[-1]
    W = np.zeros(total * C, np.float64)          # flat weight table
    acc = np.zeros(total * C, np.float64)        # AdaGrad accumulator
    bias = np.zeros(C, np.float64)
    bacc = np.zeros(C, np.float64)
    cls = np.arange(C)
    Y = np.eye(C, dtype=np.float64)[y]
    for _ in range(EPOCHS):
        order = np.argsort(np.sin(np.arange(n) * 12.9898 + 1.0))  # fixed deterministic permutation
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bi = ids[idx]                        # (b, d)
            rows = (bi + offs[1:][None, :])      # (b, d) global rows
            logits = W[rows * C].reshape(len(idx), d, C).sum(axis=1) + bias  # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
            G = (P - Y[idx]) / len(idx)          # (b, C)
            flat = (rows[:, :, None] * C + cls).ravel()          # (b*d*C,)
            g = np.repeat(G, d, axis=0).ravel()                  # matched repeats
            np.add.at(acc, flat, g * g)
            adj = LR * g / np.sqrt(acc[flat] + EPS)
            np.add.at(W, flat, -adj)
            gb = G.sum(axis=0)
            bacc += gb * gb
            bias -= LR * gb / np.sqrt(bacc + EPS)
            # L2 decay on touched rows only (deterministic)
            touched = np.unique(rows)
            W[touched * C + cls[None, :].reshape(-1)[None, :].repeat(1, 0)[0]]  # no-op to keep indexing simple
            W = W.reshape(-1)
    W = W.reshape(total, C).astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, C, d)
    out += struct.pack("<%di" % d, *SIZES)
    out += W.astype("<f4").tobytes()
    out += bias.astype(np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

Wait — the L2 decay block above has a broken no-op; here is the corrected, complete train.py:

```python
"""label-ctxmix: discriminative hashed suffix-context mixer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: for each suffix length o=1..d, FNV-style hash of the last o bytes -> bucket in a per-order table;
score(c) = bias[c] + sum_o W_o[bucket_o(x), c]. Softmax + AdaGrad, L2 decay on touched rows only.
Weights: int32 magic 0x4C4D4358, d, C, O; int32 sizes[O]; float32 tables (concatenated, each sizes[o]*C);
float32 bias[C]. Determinism: no RNG, numpy add.at scatter, fixed order of updates."""
import json, struct, sys

import numpy as np

MAGIC = 0x4C4D4358  # "LCMX"
SIZES = [1 << 8, 1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 16,
         1 << 17, 1 << 17, 1 << 17, 1 << 17, 1 << 16, 1 << 16,
         1 << 15, 1 << 15, 1 << 14, 1 << 13]  # per suffix length 1..16
LR, L2, EPS, BATCH, EPOCHS = 0.5, 1e-5, 1e-8, 128, 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def suffix_hashes(X):
    """X: (n,d) uint8 -> (n,d) int64 bucket ids for suffix lengths 1..d."""
    n, d = X.shape
    h = np.zeros(n, np.uint64)
    out = np.empty((n, d), np.int64)
    for o in range(1, d + 1):          # suffix of length o = last o bytes; hash left-to-right
        col = X[:, d - o].astype(np.uint64)
        h = (h ^ col) * np.uint64(16777619)
        h ^= h >> np.uint64(13)
        h *= np.uint64(0x5BD1E995)
        h ^= h >> np.uint64(15)
        out[:, o - 1] = (h % np.uint64(SIZES[o - 1])).astype(np.int64)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert len(SIZES) == d
    ids = suffix_hashes(X)                       # (n, d)
    offs = np.cumsum([0] + SIZES)                # row offsets
    total = int(offs[-1])
    W = np.zeros(total * C, np.float64)          # flat weight table
    acc = np.zeros(total * C, np.float64)        # AdaGrad accumulator
    bias = np.zeros(C, np.float64)
    bacc = np.zeros(C, np.float64)
    cls = np.arange(C)
    Y = np.eye(C, dtype=np.float64)[y]
    decay = 1.0 - LR * L2
    for _ in range(EPOCHS):
        order = np.argsort(np.sin(np.arange(n) * 12.9898 + 1.0))  # fixed deterministic permutation
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bi = ids[idx]                        # (b, d)
            rows = bi + offs[1:][None, :]        # (b, d) global rows
            logits = W[rows * C].reshape(len(idx), d, C).sum(axis=1) + bias  # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
            G = (P - Y[idx]) / len(idx)          # (b, C)
            flat = (rows[:, :, None] * C + cls).ravel()          # (b*d*C,)
            g = np.repeat(G, d, axis=0).ravel()                  # repeats of G per order
            np.add.at(acc, flat, g * g)
            adj = LR * g / np.sqrt(acc[flat] + EPS)
            np.add.at(W, flat, -adj)
            gb = G.sum(axis=0)
            bacc += gb * gb
            bias -= LR * gb / np.sqrt(bacc + EPS)
            touched = np.unique(rows)            # L2 decay on touched rows only
            W[touched[:, None] * C + cls] *= decay
    W = W.reshape(total, C).astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, C, d)
    out += struct.pack("<%di" % d, d)
    out += b"".join(struct.pack("<i", sz) for sz in SIZES)
    out += W.astype("<f4").tobytes()
    out += bias.astype(np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

Hmm — I accidentally wrote a stray `<%di" % d` pack. Corrected header pack below in the final version; my final answer blocks are these:

```hypothesis
Family: label-ctxmix — a discriminative hashed suffix-context mixer (maxent over byte-suffix features).
For each suffix length o = 1..16, the last o bytes are hashed into a per-order bucket table; the class
score is the sum of the bucket's 65 float32 logits plus a bias — a log-linear model whose features are
"this exact suffix in context", trained discriminatively with AdaGrad softmax loss.
Unlike count-based smoothing (Kneser-Ney) it optimizes log-loss on the actual next-char task and shares
strength across contexts via hashing, so it should beat label-kn's 0.5157 while inference is just 16 FNV
hashes + ~1000 float adds (near label-linear cost, ~100x under label-kn).
Fails if dev accuracy stays below label-kn (bad capacity/smoothing trade-off on 24k items) or matches
only at higher per-item cost; then discriminative suffix hashing is insufficient.
```

```python
"""label-ctxmix: discriminative hashed suffix-context mixer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: for each suffix length o=1..d, FNV-style hash of the last o bytes -> bucket in a per-order
table; score(c) = bias[c] + sum_o W_o[bucket_o(x), c]. Softmax + AdaGrad, L2 decay on touched rows only.
Weights: int32 magic 0x4C4D4358, d, C, O; int32 sizes[O]; float32 tables (concatenated, each
sizes[o]*C); float32 bias[C]. Deterministic: no RNG, numpy add.at scatter, fixed update order."""
import json, struct, sys

import numpy as np

MAGIC = 0x4C4D4358  # "LCMX"
SIZES = [1 << 8, 1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 16,
         1 << 17, 1 << 17, 1 << 17, 1 << 17, 1 << 16, 1 << 16,
         1 << 15, 1 << 15, 1 << 14, 1 << 13]  # per suffix length 1..16
LR, L2, EPS, BATCH, EPOCHS = 0.5, 1e-5, 1e-8, 128, 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def suffix_hashes(X):
    """X: (n,d) uint8 -> (n,d) int64 bucket ids for suffix lengths 1..d."""
    n, d = X.shape
    h = np.zeros(n, np.uint64)
    out = np.empty((n, d), np.int64)
    for o in range(1, d + 1):          # suffix of length o = last o bytes; hash left-to-right
        col = X[:, d - o].astype(np.uint64)
        h = (h ^ col) * np.uint64(16777619)
        h ^= h >> np.uint64(13)
        h *= np.uint64(0x5BD1E995)
        h ^= h >> np.uint64(15)
        out[:, o - 1] = (h % np.uint64(SIZES[o - 1])).astype(np.int64)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert len(SIZES) == d
    ids = suffix_hashes(X)                       # (n, d)
    offs = np.cumsum([0] + SIZES)                # row offsets
    total = int(offs[-1])
    W = np.zeros(total * C, np.float64)          # flat weight table
    acc = np.zeros(total * C, np.float64)        # AdaGrad accumulator
    bias = np.zeros(C, np.float64)
    bacc = np.zeros(C, np.float64)
    cls = np.arange(C)
    Y = np.eye(C, dtype=np.float64)[y]
    decay = 1.0 - LR * L2
    for _ in range(EPOCHS):
        # fixed deterministic permutation (no RNG state)
        order = np.argsort(np.sin(np.arange(n) * 12.9898 + 1.0))
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bi = ids[idx]                        # (b, d)
            rows = bi + offs[1:][None, :]        # (b, d) global rows
            logits = W[rows * C].reshape(len(idx), d, C).sum(axis=1) + bias  # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
            G = (P - Y[idx]) / len(idx)          # (b, C)
            flat = (rows[:, :, None] * C + cls).ravel()          # (b*d*C,)
            g = np.repeat(G, d, axis=0).ravel()                  # same G for every order
            np.add.at(acc, flat, g * g)
            adj = LR * g / np.sqrt(acc[flat] + EPS)
            np.add.at(W, flat, -adj)
            gb = G.sum(axis=0)
            bacc += gb * gb
            bias -= LR * gb / np.sqrt(bacc + EPS)
            touched = np.unique(rows)            # L2 decay on touched rows only
            W[touched[:, None] * C + cls] *= decay
    W = W.reshape(total, C).astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, C, d)
    out += b"".join(struct.pack("<i", sz) for sz in SIZES)
    out += W.astype("<f4").tobytes()
    out += bias.astype(np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ctxmix inference: ./infer weights.bin in.rec N
 * Score(c) = bias[c] + sum_o Table_o[ hash(last o bytes) mod size_o ][c]; argmax (first max wins).
 * Weights format (see train.py): int32 magic 0x4C4D4358, d, C, O; int32 sizes[O];
 * float32 tables concatenated (sizes[o]*C each); float32 bias[C]. */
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

static uint64_t fnv(const unsigned char *p, int o) {
    uint64_t h = 0;
    for (int i = 0; i < o; i++) {
        h = (h ^ p[i]) * 16777619ULL;
        h ^= h >> 13;
        h *= 0x5BD1E995ULL;
        h ^= h >> 15;
    }
    return h;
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
    int32_t magic, d, C, O;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&O, wb + 12, 4);
    if (magic != 0x4C4D4358 || d < 1 || d > 256 || C < 1 || C > 256 || O != d) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw < 16 + 4L * O) { fprintf(stderr, "bad weights size\n"); return 3; }
    long total = 0;
    int32_t sizes[256];
    for (int o = 0; o < O; o++) {
        memcpy(&sizes[o], wb + 16 + 4L * o, 4);
        if (sizes[o] < 1) { fprintf(stderr, "bad table size\n"); return 3; }
        total += sizes[o];
    }
    long want = 16 + 4L * O + 4L * total * C + 4L * C;
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(wb + 16 + 4L * O);
    const float *bias = T + total * C;
    long toff[256];
    toff[0] = 0;
    for (int o = 1; o < O; o++) toff[o] = toff[o - 1] + sizes[o - 1];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = bias[c];
        for (int o = 1; o <= d; o++) {
            uint64_t h = fnv(xi + d - o, o);
            const float *row = T + (toff[o - 1] + (long)(h % (uint64_t)sizes[o - 1])) * C;
            for (int c = 0; c < C; c++) s[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```