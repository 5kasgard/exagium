```hypothesis
Family: label-proto (prototype-based nearest-centroid classifier with K prototypes per class learned by k-means).
Why: Optdigits has clear, multimodal class clusters; multiple prototypes capture within-class variation better than a single linear separator (label-linear) while being far faster than full k-NN (label-knn). K is chosen on the tuning split (last 20% of train) then refit on all data.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost (Ir/item) ≥ label-linear's 5059.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
CANDIDATE_K = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
MAX_ITER = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(X, K, rng):
    n, d = X.shape
    if n <= K:
        cents = np.zeros((K, d), dtype=np.uint8)
        cents[:n] = X
        return cents
    idx = rng.permutation(n)[:K]
    cents = X[idx].astype(np.float32)
    for _ in range(MAX_ITER):
        diff = X[:, None, :].astype(np.float32) - cents[None, :, :]
        dist = np.sum(np.abs(diff), axis=2)
        assign = np.argmin(dist, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += X[i].astype(np.float32)
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                new_cents[k] /= counts[k]
            else:
                new_cents[k] = X[rng.integers(n)].astype(np.float32)
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return np.round(cents).astype(np.uint8)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n = len(X)
    split = n - n // 5
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    
    best_K = 1
    best_acc = -1
    rng = np.random.default_rng(SEED)
    
    for K in CANDIDATE_K:
        prototypes = []
        for c in range(C):
            mask = (y_train == c)
            if not np.any(mask):
                prototypes.append(np.zeros((K, d), dtype=np.uint8))
                continue
            Xc = X_train[mask]
            cents = kmeans_class(Xc, K, rng)
            prototypes.append(cents)
        prototypes = np.concatenate(prototypes, axis=0)
        correct = 0
        for i in range(len(X_tune)):
            x = X_tune[i].astype(np.int16)
            diff = np.abs(prototypes.astype(np.int16) - x[None, :])
            dist = np.sum(diff, axis=1)
            pred = np.argmin(dist) // K
            if pred == y_tune[i]:
                correct += 1
        acc = correct / len(X_tune)
        if acc > best_acc:
            best_acc = acc
            best_K = K
    
    prototypes = []
    for c in range(C):
        mask = (y == c)
        Xc = X[mask]
        cents = kmeans_class(Xc, best_K, rng)
        prototypes.append(cents)
    prototypes = np.concatenate(prototypes, axis=0)
    
    magic = 0x544F5250
    out = struct.pack("<4i", magic, d, best_K, C)
    out += prototypes.tobytes()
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 10 || K < 1 || K > 256) { fprintf(stderr, "bad weights params\n"); return 3; }
    int nproto = K * C;
    long expected = 16 + (long)nproto * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *protos = (const unsigned char *)(hd + 4);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best_class;
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        int best_proto = 0;
        int best_dist = 0x7fffffff;
        
        for (int p = 0; p < nproto; p++) {
            const unsigned char *proto = protos + (long)p * d;
            int dist = 0;
            for (int j = 0; j < d; j++) {
                int diff = xi[j] - proto[j];
                if (diff < 0) diff = -diff;
                dist += diff;
                if (dist >= best_dist) break;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        best_class = (unsigned char)(best_proto / K);
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```