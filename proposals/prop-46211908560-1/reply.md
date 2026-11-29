```hypothesis
Family: label-proto (prototype-based nearest-neighbor with per-class k-means prototypes).
Why: 8x8 digit images have distinct modes per class (e.g., different writing styles); a few prototypes per class capture non-linear boundaries better than a single linear separator, while inference remains fast (O(P*d) with P≈30, d=64) and weights tiny.
Failure: If dev accuracy ≤ 0.9613 (label-linear), the prototype approach adds no value for this task.
```
```python
import json, struct, sys
import numpy as np

SEED = 12345
MAX_ITER = 100
CANDIDATE_K = [2, 3, 4, 5]  # prototypes per class to try on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_pp_init(X, K, rng):
    n, d = X.shape
    centroids = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for k in range(1, K):
        diff = X - centroids[k-1]
        d2 = np.sum(diff * diff, axis=1)
        np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[k] = X[idx]
    return centroids

def kmeans(X, K, rng, max_iter=100):
    n, d = X.shape
    if n <= K:
        cents = X[:K].astype(np.float32)
        if n < K:
            cents[n:] = cents[0]
        return cents
    Xf = X.astype(np.float32)
    cents = kmeans_pp_init(Xf, K, rng)
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        diff = Xf[:, None, :] - cents[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dist2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            mask = (labels == k)
            if np.any(mask):
                cents[k] = Xf[mask].mean(axis=0)
            else:
                cents[k] = Xf[rng.integers(n)]
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_K = CANDIDATE_K[0]
    best_acc = -1.0

    for K in CANDIDATE_K:
        prototypes_list = []
        proto_classes_list = []
        for c in range(C):
            Xc = X_train[y_train == c]
            if len(Xc) == 0:
                continue
            rng = np.random.default_rng(SEED + c * 100 + K)
            cents = kmeans(Xc, K, rng, MAX_ITER)
            cents_uint8 = np.clip(np.rint(cents), 0, 255).astype(np.uint8)
            prototypes_list.append(cents_uint8)
            proto_classes_list.append(np.full(K, c, dtype=np.uint8))
        if not prototypes_list:
            continue
        prototypes = np.vstack(prototypes_list)
        proto_classes = np.concatenate(proto_classes_list)
        P = prototypes.shape[0]

        correct = 0
        for i in range(len(X_tune)):
            xi = X_tune[i].astype(np.int32)
            diff = prototypes.astype(np.int32) - xi
            dist2 = np.sum(diff * diff, axis=1)
            pred = proto_classes[np.argmin(dist2)]
            if pred == y_tune[i]:
                correct += 1
        acc = correct / len(X_tune)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    prototypes_list = []
    proto_classes_list = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        rng = np.random.default_rng(SEED + c * 100 + best_K)
        cents = kmeans(Xc, best_K, rng, MAX_ITER)
        cents_uint8 = np.clip(np.rint(cents), 0, 255).astype(np.uint8)
        prototypes_list.append(cents_uint8)
        proto_classes_list.append(np.full(best_K, c, dtype=np.uint8))
    prototypes = np.vstack(prototypes_list)
    proto_classes = np.concatenate(proto_classes_list)
    P = prototypes.shape[0]

    magic = 0x544F5250  # 'PROT' little-endian
    out = struct.pack("<4i", magic, d, P, C)
    out += prototypes.tobytes()
    out += proto_classes.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || C != 10 || P <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)P * d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *proto = (unsigned char *)(hd + 4);
    unsigned char *proto_class = proto + (long)P * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const unsigned char *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) {
                int diff = (int)xi[j] - (int)pr[j];
                dist += (float)diff * (float)diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```