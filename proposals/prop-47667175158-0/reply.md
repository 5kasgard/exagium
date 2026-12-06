```hypothesis
Family: label-proto (prototype-based classifier using per-class k-means).
Why: Optdigits classes exhibit multi-modal variation (different writing styles per digit); multiple prototypes per class capture this better than a single linear boundary. Per-pixel z-scoring matches label-linear preprocessing. K (prototypes per class) is chosen on the tuning split (last 20% of train).
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 15000 (≈3× linear cost).
```
```python
"""label-proto: prototype classifier (per-class k-means) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights: magic 0x50524F54, d, C, K; float32 mean[d], std[d], proto[C*K][d]."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_K = 5
KM_ITERS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(Xc, K, rng):
    """k-means++ init + Lloyd on Xc (n_c, d). Returns (K, d) centroids."""
    n, d = Xc.shape
    if n <= K:
        # pad with copies if fewer samples than K
        cents = Xc[:K].copy()
        if n < K:
            cents[n:] = cents[0]
        return cents
    # k-means++ initialization
    cents = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    cents[0] = Xc[idx]
    for k in range(1, K):
        dist2 = np.min(np.sum((Xc[:, None] - cents[:k]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[k] = Xc[idx]
    # Lloyd iterations
    for _ in range(KM_ITERS):
        # assign
        dist2 = np.sum((Xc[:, None] - cents) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        # update
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += Xc[i]
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                new_cents[k] /= counts[k]
            else:
                new_cents[k] = cents[k]  # keep old
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]

    rng = np.random.default_rng(SEED)

    # z-score per pixel (ordinal)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # split: last 20% for tuning
    n = len(Z)
    split = n - n // 5
    Z_tr, y_tr = Z[:split], y[:split]
    Z_va, y_va = Z[split:], y[split:]

    best_K, best_acc = 1, -1.0
    for K in range(1, MAX_K + 1):
        # train per-class k-means on training split
        protos = np.empty((C * K, d), dtype=np.float32)
        for c in range(C):
            Xc = Z_tr[y_tr == c]
            cents = kmeans_class(Xc, K, rng)
            protos[c * K:(c + 1) * K] = cents

        # evaluate on validation
        correct = 0
        for i in range(len(Z_va)):
            z = Z_va[i]
            dist2 = np.sum((protos - z) ** 2, axis=1)
            pred = np.argmin(dist2) // K
            if pred == y_va[i]:
                correct += 1
        acc = correct / len(Z_va)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on full data with best_K
    protos = np.empty((C * best_K, d), dtype=np.float32)
    for c in range(C):
        Xc = Z[y == c]
        cents = kmeans_class(Xc, best_K, rng)
        protos[c * best_K:(c + 1) * best_K] = cents

    # write weights
    magic = 0x50524F54  # "PROT"
    out = struct.pack("<4i", magic, d, C, best_K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output: 1 byte class index. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t *)(wb + 4);
    int32_t C = *(int32_t *)(wb + 8);
    int32_t K = *(int32_t *)(wb + 12);
    if (d <= 0 || C <= 0 || K <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)d * 4 * 2 + (long)C * K * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std  = mean + d;
    const float *proto = std + d;  /* [C*K][d] row-major */

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *p = proto + ((long)c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = norm[j] - p[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```