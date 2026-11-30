```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means).
Why: Optdigits classes have distinct visual modes; a small set of learned prototypes per class captures non-linear boundaries better than a linear model while staying far cheaper than k-NN at inference. Fixed per-feature z-scoring matches the card's ordinal types.
Failure signal: Dev accuracy ≤ label-linear (0.9613) or inference cost ≥ label-mlp16 (8685 Ir/item).
```

```python
"""label-proto: prototype classifier with per-class k-means on z-scored ordinal features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, numpy+stdlib only.
Weights: magic 0x50524F54, d, K, C; float32 mean[d], inv_std[d]; float32 proto[C][K][d]."""
import json, math, struct, sys

import numpy as np

K = 8                 # prototypes per class
SEED = 1
KM_ITERS = 20         # k-means iterations
KM_RESTARTS = 3       # restarts per class (best inertia)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, iters=KM_ITERS, restarts=KM_RESTARTS):
    """Return (K, d) centroids for X (n, d). k-means++ init, multiple restarts."""
    n, d = X.shape
    best_cent = None
    best_inertia = float('inf')
    for _ in range(restarts):
        # k-means++ initialization
        cent = np.empty((K, d), np.float32)
        idx = rng.integers(n)
        cent[0] = X[idx]
        dist2 = np.full(n, np.inf, np.float32)
        for k in range(1, K):
            d2 = ((X - cent[k-1])**2).sum(axis=1)
            np.minimum(dist2, d2, out=dist2)
            probs = dist2 / dist2.sum()
            idx = rng.choice(n, p=probs)
            cent[k] = X[idx]
        # Lloyd iterations
        for _ in range(iters):
            # assign
            diff = X[:, None, :] - cent[None, :, :]   # (n, K, d)
            dist2 = (diff**2).sum(axis=2)             # (n, K)
            assign = dist2.argmin(axis=1)             # (n,)
            # update
            new_cent = np.zeros_like(cent)
            counts = np.zeros(K, np.int32)
            for i in range(n):
                a = assign[i]
                new_cent[a] += X[i]
                counts[a] += 1
            for k in range(K):
                if counts[k]:
                    new_cent[k] /= counts[k]
                else:
                    # reinitialize empty cluster to random point
                    new_cent[k] = X[rng.integers(n)]
            if np.allclose(cent, new_cent):
                cent = new_cent
                break
            cent = new_cent
        # compute inertia
        diff = X[:, None, :] - cent[None, :, :]
        dist2 = (diff**2).sum(axis=2)
        inertia = dist2.min(axis=1).sum()
        if inertia < best_inertia:
            best_inertia = inertia
            best_cent = cent.copy()
    return best_cent


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # z-score per feature (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = (X.astype(np.float32) - mu) * inv_sd   # (n, d)

    # per-class k-means
    protos = np.empty((C, K, d), np.float32)
    for c in range(C):
        Xc = Z[y == c]
        if len(Xc) == 0:
            protos[c] = rng.uniform(-3, 3, (K, d)).astype(np.float32)
        elif len(Xc) <= K:
            # pad with copies if fewer points than K
            protos[c, :len(Xc)] = Xc
            for k in range(len(Xc), K):
                protos[c, k] = Xc[rng.integers(len(Xc))]
        else:
            protos[c] = kmeans(Xc, K, rng)

    # pack weights
    # magic, d, K, C
    hdr = struct.pack("<4i", 0x50524F54, d, K, C)
    body = mu.astype("<f4").tobytes() + inv_sd.astype("<f4").tobytes() + protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (nearest prototype).
 * Weights: magic 0x50524F54, d, K, C; float32 mean[d], inv_std[d]; float32 proto[C][K][d]. */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *proto = inv_std + d;   // [C][K][d]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = (float *)malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score normalize
        for (int j = 0; j < d; j++) {
            znorm[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // find nearest prototype
        float best_dist2 = 1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
                const float *cent = proto + ((long)c * K + p) * d;
                float dist2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = znorm[j] - cent[j];
                    dist2 += diff * diff;
                    if (dist2 >= best_dist2) break;  // early exit
                }
                if (dist2 < best_dist2) {
                    best_dist2 = dist2;
                    best_class = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```