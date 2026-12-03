```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of prototypes per class; inference is just nearest-prototype search, which is extremely fast (O(prototypes * features)). On optdigits the 64 ordinal features (0..16) are low-dimensional and on a common scale, so Euclidean distance works well. We tune prototypes-per-class (1..5), learning rate, and epochs on the last 20% of train.in, then train on all data. If dev accuracy ≤ 0.9613 (label-linear) or instructions/item ≥ 5058 (label-linear), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
P_GRID = [1, 2, 3, 4, 5]
LR_GRID = [0.1, 0.05, 0.01]
EPOCHS_GRID = [10, 20, 30]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def lvq_train(X, y, C, P, lr, epochs, rng):
    """X: (n, d) float32 normalized, y: (n,) int. Returns prototypes (C*P, d) float32."""
    n, d = X.shape
    # Initialize prototypes: for each class, pick P random samples from that class
    protos = np.zeros((C * P, d), dtype=np.float32)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=P, replace=len(idx) < P)
        protos[c * P:(c + 1) * P] = X[chosen]
    # Training
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            # Find nearest prototype
            diffs = protos - x
            dists = np.sum(diffs * diffs, axis=1)
            best = np.argmin(dists)
            best_class = best // P
            if best_class == y[i]:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])
    return protos

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]
    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train_bytes, X_tune_bytes = X_bytes[:split], X_bytes[split:]
    y_train, y_tune = y[:split], y[split:]
    # Normalize using training statistics (per feature)
    mu = X_train_bytes.mean(axis=0).astype(np.float32)
    sd = X_train_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    def normalize(Xb):
        return ((Xb.astype(np.float32) - mu) / sd).astype(np.float32)
    X_train = normalize(X_train_bytes)
    X_tune = normalize(X_tune_bytes)
    rng = np.random.default_rng(SEED)
    # Grid search on tuning split
    best_acc = -1.0
    best_params = None
    best_protos = None
    for P in P_GRID:
        for lr in LR_GRID:
            for epochs in EPOCHS_GRID:
                protos = lvq_train(X_train, y_train, C, P, lr, epochs, rng)
                # Evaluate on tuning set
                diffs = protos[:, None, :] - X_tune[None, :, :]  # (C*P, n_tune, d)
                dists = np.sum(diffs * diffs, axis=2)          # (C*P, n_tune)
                pred_proto = np.argmin(dists, axis=0)           # (n_tune,)
                pred_class = pred_proto // P
                acc = np.mean(pred_class == y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (P, lr, epochs)
                    best_protos = protos.copy()
    print(f"Best tuning acc: {best_acc:.4f} with P={best_params[0]}, lr={best_params[1]}, epochs={best_params[2]}", file=sys.stderr)
    # Retrain on all data with best params
    X_all = normalize(X_bytes)
    rng = np.random.default_rng(SEED)  # reset for deterministic final training
    final_protos = lvq_train(X_all, y, C, *best_params, rng)
    # Write weights.bin: magic, d, C, P, mu[d], sd[d], protos[C*P*d]
    P_best = best_params[0]
    magic = 0x4C565131  # "LVQ1"
    hdr = struct.pack("<4i", magic, d, C, P_best)
    out = hdr + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + final_protos.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x4C565131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], P = hdr[3];
    if (d != 64 || C != 10 || P < 1 || P > 5) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)C * P * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hdr + 4);
    const float *sd = mu + d;
    const float *protos = sd + d;  // size C*P*d
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mu[j]) / sd[j];
        }
        float best_dist = 1e30f;
        int best_proto = 0;
        for (int p = 0; p < C * P; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        unsigned char best_class = best_proto / P;
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```