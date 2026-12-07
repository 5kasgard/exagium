```hypothesis
Family: label-lvq (Learning Vector Quantization). 
Why: Optdigits has 64 ordinal pixel features (0-16) and 10 classes. LVQ learns a small set of prototypes per class (e.g., 5) in z-scored space, giving a non-linear decision boundary with very fast inference (50 prototypes * 64 dims = 3200 FLOPs). It should beat linear (0.961) and approach MLP/GBDT accuracy while being lighter than MLP. 
Failure sign: If dev accuracy stays below 0.965 or inference cost exceeds label-mlp16, the prototype count or LVQ tuning is insufficient.
```

```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic, d, n_protos, C, mean[d], std[d], protos[n_protos*d], proto_labels[n_protos]."""
import json, math, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 5
LVQ_EPOCHS = 10
LVQ_LR = 0.1
LVQ_LR_DECAY = 0.9
KMEANS_ITERS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng, max_iter=KMEANS_ITERS):
    # X: (n, d), k: int. Returns centroids (k, d)
    n, d = X.shape
    if n <= k:
        # pad with zeros if not enough points
        cents = np.zeros((k, d), dtype=np.float32)
        cents[:n] = X
        return cents
    idx = rng.choice(n, k, replace=False)
    cents = X[idx].copy()
    for _ in range(max_iter):
        # assign
        diff = X[:, None, :] - cents[None, :, :]  # (n, k, d)
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += X[i]
            counts[c] += 1
        for j in range(k):
            if counts[j] > 0:
                new_cents[j] /= counts[j]
            else:
                # reinitialize empty cluster randomly
                new_cents[j] = X[rng.integers(n)]
        if np.allclose(cents, new_cents):
            break
        cents = new_cents
    return cents.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # z-score per feature
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    # initial prototypes per class via k-means
    protos_list = []
    proto_labels = []
    for c in range(C):
        Zc = Z[y == c]
        cents = kmeans(Zc, PROTOS_PER_CLASS, rng)
        protos_list.append(cents)
        proto_labels.extend([c] * PROTOS_PER_CLASS)
    protos = np.vstack(protos_list).astype(np.float32)  # (n_protos, d)
    proto_labels = np.array(proto_labels, dtype=np.int32)
    n_protos = protos.shape[0]

    # LVQ1 training
    lr = LVQ_LR
    n = Z.shape[0]
    for epoch in range(LVQ_EPOCHS):
        order = rng.permutation(n)
        for i in order:
            z = Z[i]
            # find nearest prototype
            diff = protos - z
            dist2 = np.sum(diff * diff, axis=1)
            j = np.argmin(dist2)
            if proto_labels[j] == y[i]:
                protos[j] += lr * (z - protos[j])
            else:
                protos[j] -= lr * (z - protos[j])
        lr *= LVQ_LR_DECAY

    # pack weights
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, n_protos, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += proto_labels.astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (nearest prototype).
 * Weights format: magic(4), d(4), n_protos(4), C(4), mean[d], std[d], protos[n_protos*d], proto_labels[n_protos]. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_protos = hd[2], C = hd[3];
    if (d != 64 || C != 10 || n_protos <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)n_protos * d + n_protos);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *protos = std + d;
    const int32_t *proto_labels = (const int32_t *)(protos + (long)n_protos * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = ((float)xi[j] - mean[j]) / std[j];
        }
        float best_dist = 1e30f;
        int best_proto = 0;
        for (int p = 0; p < n_protos; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        unsigned char out = (unsigned char)proto_labels[best_proto];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```