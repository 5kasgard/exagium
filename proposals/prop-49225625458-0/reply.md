```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of prototypes per class via competitive learning, capturing non-linear boundaries that linear models miss. On optdigits (8x8 pixels, 10 classes), LVQ historically reaches ~97-98% accuracy with 3-5 prototypes/class. Inference computes squared Euclidean distance to 30-50 prototypes × 64 dims (~2000-3000 FLOPs), competitive with label-linear's 640 FLOPs but higher accuracy. Failure mode: if prototypes overfit the small training set (2867 samples), dev accuracy drops below label-linear's 96.13%.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Tunes M (prototypes/class) and epochs on last 20% of train, then retrains on all.
Weights: magic 0x4C565131, d, M, C; float32 mean[d], std[d]; float32 prototypes[C*M][d]."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
M_CANDIDATES = [2, 3, 4, 5]
EPOCH_CANDIDATES = [10, 20, 30, 40]
INIT_LR, FINAL_LR = 0.1, 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lvq_train(X, y, C, M, epochs, rng):
    """X: (n, d) float32 normalized. Returns prototypes (C*M, d) float32."""
    n, d = X.shape
    protos = np.zeros((C * M, d), np.float32)
    # Initialize: per class, pick M random samples
    for c in range(C):
        cls_idx = np.where(y == c)[0]
        idx = rng.choice(cls_idx, M, replace=False)
        protos[c * M:(c + 1) * M] = X[idx]
    # Training epochs
    for ep in range(epochs):
        lr = INIT_LR * (1 - ep / epochs) + FINAL_LR * (ep / epochs)
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            label = y[i]
            # Squared Euclidean distance to all prototypes
            diff = protos - x
            dists = np.sum(diff * diff, axis=1)
            nearest = int(np.argmin(dists))
            nearest_class = nearest // M
            if nearest_class == label:
                protos[nearest] += lr * (x - protos[nearest])
            else:
                protos[nearest] -= lr * (x - protos[nearest])
    return protos


def evaluate(X, y, protos, C, M):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        diff = protos - X[i]
        dists = np.sum(diff * diff, axis=1)
        nearest = int(np.argmin(dists))
        pred = nearest // M
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_raw.shape[0]

    # Split for tuning: last 20% by file order
    split = int(n * (1 - TUNE_FRAC))
    X_tr_raw, X_va_raw = X_raw[:split], X_raw[split:]
    y_tr, y_va = y[:split], y[split:]

    # Normalize using train split statistics
    mean = X_tr_raw.mean(axis=0).astype(np.float32)
    std = X_tr_raw.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_tr = ((X_tr_raw - mean) / std).astype(np.float32)
    X_va = ((X_va_raw - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    best_acc, best_M, best_epochs = -1.0, M_CANDIDATES[0], EPOCH_CANDIDATES[0]

    for M in M_CANDIDATES:
        for epochs in EPOCH_CANDIDATES:
            protos = lvq_train(X_tr, y_tr, C, M, epochs, rng)
            acc = evaluate(X_va, y_va, protos, C, M)
            if acc > best_acc:
                best_acc, best_M, best_epochs = acc, M, epochs

    # Retrain on all data with best hyperparameters
    mean_all = X_raw.mean(axis=0).astype(np.float32)
    std_all = X_raw.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all = ((X_raw - mean_all) / std_all).astype(np.float32)
    rng_final = np.random.default_rng(SEED)
    protos_final = lvq_train(X_all, y, C, best_M, best_epochs, rng_final)

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, best_M, C)
    out += mean_all.tobytes()
    out += std_all.tobytes()
    out += protos_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output: 1 byte class index.
 * Weights format: magic 0x4C565131, d, M, C; float32 mean[d], std[d], protos[C*M][d]. */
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
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d <= 0 || M <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)d * 2 * 4 + (long)C * M * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std = mean + d;
    const float *protos = std + d;
    int P = C * M;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];
        float best_dist = 1e30f; int best_proto = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *pr = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_proto = p; }
        }
        unsigned char pred = (unsigned char)(best_proto / M);
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```