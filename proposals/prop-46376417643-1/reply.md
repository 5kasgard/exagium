```hypothesis
Family: label-lvq (Learning Vector Quantization).
Why: Optdigits forms tight clusters in pixel space; LVQ learns a small set of discriminative prototypes per class (3×10=30 total), giving near-kNN accuracy with fixed low inference cost. Z-scored pixels make Euclidean distance meaningful.
Failure: If dev accuracy ≤0.9613 (label-linear) or Ir/item >6000 (label-linear cost ×1.2).
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Grid-searches K∈{2,3,4}, eta0∈{0.05,0.1,0.2} on last 20% tuning split,
then retrains on all data. Exports: magic, d, C, K, mean[d], inv_std[d], proto[K*C][d] (float32 LE)."""
import json, math, struct, sys
import numpy as np

SEED = 1
EPOCHS = 30
DECAY = 0.95
K_CHOICES = [2, 3, 4]
ETA_CHOICES = [0.05, 0.1, 0.2]
MAGIC = 0x4C565131  # "LVQ1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 10
    
    rng = np.random.default_rng(SEED)
    n_train = int(0.8 * n)
    idx_train = np.arange(n_train)
    idx_tune = np.arange(n_train, n)
    
    best_acc = -1.0
    best_K = 3
    best_eta0 = 0.1
    best_proto = None
    best_mean = None
    best_inv_std = None
    
    for K in K_CHOICES:
        for eta0 in ETA_CHOICES:
            X_train = X[idx_train].astype(np.float64)
            mean = X_train.mean(axis=0)
            std = X_train.std(axis=0)
            std[std == 0] = 1.0
            inv_std = 1.0 / std
            
            Z_train = ((X[idx_train].astype(np.float32) - mean.astype(np.float32)) * inv_std.astype(np.float32))
            Z_tune = ((X[idx_tune].astype(np.float32) - mean.astype(np.float32)) * inv_std.astype(np.float32))
            y_train = y[idx_train]
            y_tune = y[idx_tune]
            
            proto_list = []
            proto_classes = []
            for c in range(C):
                class_idx = np.where(y_train == c)[0]
                if len(class_idx) < K:
                    chosen = rng.choice(class_idx, K, replace=True)
                else:
                    chosen = rng.choice(class_idx, K, replace=False)
                for idx in chosen:
                    proto_list.append(Z_train[idx].copy())
                    proto_classes.append(c)
            prototypes = np.stack(proto_list, axis=0).astype(np.float32)
            proto_classes = np.array(proto_classes, dtype=np.int32)
            
            eta = eta0
            for _ in range(EPOCHS):
                order = rng.permutation(len(Z_train))
                for idx in order:
                    z = Z_train[idx]
                    y_true = y_train[idx]
                    diff = prototypes - z
                    dists = np.sum(diff * diff, axis=1)
                    nearest = int(np.argmin(dists))
                    if proto_classes[nearest] == y_true:
                        prototypes[nearest] += eta * (z - prototypes[nearest])
                    else:
                        prototypes[nearest] -= eta * (z - prototypes[nearest])
                eta *= DECAY
            
            correct = 0
            for i in range(len(Z_tune)):
                z = Z_tune[i]
                diff = prototypes - z
                dists = np.sum(diff * diff, axis=1)
                pred = proto_classes[int(np.argmin(dists))]
                if pred == y_tune[i]:
                    correct += 1
            acc = correct / len(Z_tune)
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_eta0 = eta0
                best_proto = prototypes.copy()
                best_mean = mean.astype(np.float32)
                best_inv_std = inv_std.astype(np.float32)
    
    mean_full = X.astype(np.float64).mean(axis=0).astype(np.float32)
    std_full = X.astype(np.float64).std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    inv_std_full = 1.0 / std_full
    Z_full = ((X.astype(np.float32) - mean_full) * inv_std_full)
    
    rng = np.random.default_rng(SEED)
    proto_list = []
    proto_classes = []
    for c in range(C):
        class_idx = np.where(y == c)[0]
        if len(class_idx) < best_K:
            chosen = rng.choice(class_idx, best_K, replace=True)
        else:
            chosen = rng.choice(class_idx, best_K, replace=False)
        for idx in chosen:
            proto_list.append(Z_full[idx].copy())
            proto_classes.append(c)
    prototypes = np.stack(proto_list, axis=0).astype(np.float32)
    proto_classes = np.array(proto_classes, dtype=np.int32)
    
    eta = best_eta0
    for _ in range(EPOCHS):
        order = rng.permutation(len(Z_full))
        for idx in order:
            z = Z_full[idx]
            y_true = y[idx]
            diff = prototypes - z
            dists = np.sum(diff * diff, axis=1)
            nearest = int(np.argmin(dists))
            if proto_classes[nearest] == y_true:
                prototypes[nearest] += eta * (z - prototypes[nearest])
            else:
                prototypes[nearest] -= eta * (z - prototypes[nearest])
        eta *= DECAY
    
    out = struct.pack("<4i", MAGIC, d, C, best_K)
    out += best_mean.tobytes()
    out += best_inv_std.tobytes()
    out += prototypes.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-lvq: Learning Vector Quantization inference.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: 1 byte class (nearest prototype).
 * Weights format: uint32 magic(0x4C565131), int32 d, C, K; float32 mean[d], inv_std[d], proto[K*C][d]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 64 || C != 10 || K < 1 || K > 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int P = K * C;
    long expected = 16L + (long)d * 4 * 2 + (long)P * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    float *mean = (float *)(wb + 16);
    float *inv_std = mean + d;
    float *proto = inv_std + d;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        float best_dist = 1e30f;
        int best_idx = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = p;
            }
        }
        unsigned char pred = (unsigned char)(best_idx / K);
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```