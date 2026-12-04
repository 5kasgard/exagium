```hypothesis
Prototype-based classifier (label-proto) with 3 prototypes per class learned via deterministic k-means on z-scored features.
Beats label-linear by modeling non-linear class boundaries (multi-modal digit shapes) while keeping inference fast:
~1920 multiply-adds/item (10 classes × 3 protos × 64 dims). If dev accuracy ≤ 0.9613, the family fails to improve.
```
```python
"""label-proto: Prototype classifier with per-class k-means on z-scored ordinal features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic seed 1)"""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 3  # prototypes per class
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng):
    """Deterministic k-means++ (Lloyd) on float32 X [n, d]. Returns centroids [k, d]."""
    n, d = X.shape
    if n <= k:
        # Pad with zeros if needed (should not happen here)
        cents = np.zeros((k, d), np.float32)
        cents[:n] = X
        return cents
    cents = np.zeros((k, d), np.float32)
    # k-means++ init
    cents[0] = X[rng.integers(n)]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None, :] - cents[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = X[rng.choice(n, p=probs)]
    # Lloyd iterations
    for _ in range(MAX_ITER):
        # Assign
        diff = X[:, None, :] - cents[None, :, :]  # [n, k, d]
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        # Update
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        for idx, c in enumerate(assign):
            new_cents[c] += X[idx]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_cents[c] /= counts[c]
            else:
                # Re-initialize empty cluster to a random point
                new_cents[c] = X[rng.integers(n)]
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Z-score per feature (all ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    inv_sigma = (1.0 / sigma).astype(np.float32)
    Xz = ((X - mu) * inv_sigma).astype(np.float32)

    # Learn K prototypes per class
    protos = np.zeros((C * K, d), np.float32)
    for c in range(C):
        Xc = Xz[y == c]
        cents = kmeans(Xc, K, rng)
        protos[c * K:(c + 1) * K] = cents

    # Write weights: magic, d, K, C, mu[d], inv_sigma[d], protos[C*K, d]
    magic = 0x544F5250  # 'PROT' little-endian
    hdr = struct.pack("<4i", magic, d, K, C)
    out = hdr + mu.tobytes() + inv_sigma.tobytes() + protos.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input: d bytes (0..16), z-scored using stored mu, inv_sigma.
 * Distance to each prototype (C*K total), pick class of nearest prototype. */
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
    if (hd[0] != 0x544F5250) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K <= 0 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)C * K * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *inv_sigma = mu + d;
    const float *protos = inv_sigma + d;  // [C*K][d]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = (float *)malloc(d * sizeof(float));
    float *dist = (float *)malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score input
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) * inv_sigma[j];
        }

        // Compute squared Euclidean distance to each prototype
        for (int pk = 0; pk < C * K; pk++) {
            const float *p = protos + (long)pk * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - p[j];
                sum += diff * diff;
            }
            dist[pk] = sum;
        }

        // Find nearest prototype, map to class
        int best_pk = 0;
        for (int pk = 1; pk < C * K; pk++) {
            if (dist[pk] < dist[best_pk]) best_pk = pk;
        }
        unsigned char best_class = (unsigned char)(best_pk / K);
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```