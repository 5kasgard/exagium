```hypothesis
Family: label-proto (per-class k-means prototypes on z-scored 8×8 pixels).
Why: Optdigits classes form multiple compact clusters; prototypes capture non-convex shapes better than linear while staying extremely fast (K×10×64 FLOPs). Tuning K=1..5 on the 20% tail selects capacity.
Failure: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
MAX_K = 5
MAX_ITER = 100
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(X, K, rng):
    n, d = X.shape
    if n <= K:
        cents = np.zeros((K, d), np.float32)
        cents[:n] = X
        return cents
    idx = rng.choice(n, K, replace=False)
    cents = X[idx].copy()
    for _ in range(MAX_ITER):
        diff = X[:, None, :] - cents[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, np.int32)
        for i in range(n):
            k = labels[i]
            new_cents[k] += X[i]
            counts[k] += 1
        empty = counts == 0
        if np.any(empty):
            n_empty = np.sum(empty)
            idx = rng.choice(n, n_empty, replace=False)
            new_cents[empty] = X[idx]
            counts[empty] = 1
        new_cents /= counts[:, None]
        if np.max(np.abs(new_cents - cents)) < TOL:
            cents = new_cents
            break
        cents = new_cents
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y_bytes = b"".join(records(sys.argv[3]))
    y = np.frombuffer(y_bytes, dtype=np.uint8)
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]
    X_train_f = X_train.astype(np.float32)
    mean = X_train_f.mean(axis=0)
    std = X_train_f.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    def zscore(X):
        return (X.astype(np.float32) - mean) * inv_std

    Z_train = zscore(X_train)
    Z_tune = zscore(X_tune)
    rng = np.random.default_rng(SEED)
    best_K = 1
    best_acc = -1.0
    for K in range(1, MAX_K + 1):
        protos = np.zeros((C * K, d), np.float32)
        for c in range(C):
            mask = (y_train == c)
            if not np.any(mask):
                continue
            Xc = Z_train[mask]
            cents = kmeans_class(Xc, K, rng)
            protos[c * K:(c + 1) * K] = cents
        correct = 0
        for i in range(len(Z_tune)):
            z = Z_tune[i]
            diff = protos - z
            dist2 = np.sum(diff * diff, axis=1)
            pred = np.argmin(dist2) // K
            if pred == y_tune[i]:
                correct += 1
        acc = correct / len(Z_tune)
        if acc > best_acc:
            best_acc = acc
            best_K = K
    X_f = X.astype(np.float32)
    mean_full = X_f.mean(axis=0)
    std_full = X_f.std(axis=0)
    std_full[std_full == 0] = 1.0
    inv_std_full = 1.0 / std_full
    Z_full = (X_f - mean_full) * inv_std_full
    rng = np.random.default_rng(SEED)
    protos = np.zeros((C * best_K, d), np.float32)
    for c in range(C):
        mask = (y == c)
        Xc = Z_full[mask]
        cents = kmeans_class(Xc, best_K, rng)
        protos[c * best_K:(c + 1) * best_K] = cents
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, best_K, C)
    out += mean_full.astype("<f4").tobytes()
    out += inv_std_full.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 10 || K < 1 || K > 5) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * d * K * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *protos = inv_std + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) * inv_std[j];
        float best_dist = 1e30f; int best_idx = 0;
        for (int p = 0; p < K * C; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) { float diff = z[j] - proto[j]; dist += diff * diff; }
            if (dist < best_dist) { best_dist = dist; best_idx = p; }
        }
        unsigned char best_class = best_idx / K;
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```