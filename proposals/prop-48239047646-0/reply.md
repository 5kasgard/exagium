```hypothesis
Family: label-lvq1 (Learning Vector Quantization with one prototype per class).
Why: LVQ is a classic prototype-based classifier that works well on small, low-dimensional datasets like optdigits. It captures non-linear boundaries with minimal computation: inference requires only 10 prototypes × 64 dimensions = 640 multiply-adds per item, far cheaper than label-linear's 64×256 table lookups. The per-pixel z-scoring matches the data's ordinal nature.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or instructions/item ≥ label-linear's 5059.
```
```python
"""label-lvq1: LVQ with one prototype per class, per-pixel z-scoring.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy."""
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_EPOCHS = 50
INIT_LR = 0.1
LR_DECAY = 0.99
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_train = int(n * (1 - VAL_FRAC))

    rng = np.random.default_rng(SEED)

    # --- tuning split ---
    X_tr, X_val = X[:n_train], X[n_train:]
    y_tr, y_val = y[:n_train], y[n_train:]

    # compute normalization on training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def encode(X_raw):
        return ((X_raw.astype(np.float32) - mu) / sd).astype(np.float32)

    Z_tr = encode(X_tr)
    Z_val = encode(X_val)

    # initialize prototypes as class means on training split
    protos = np.zeros((C, d), dtype=np.float32)
    for c in range(C):
        mask = (y_tr == c)
        if mask.any():
            protos[c] = Z_tr[mask].mean(axis=0)
        else:
            protos[c] = rng.normal(size=d).astype(np.float32)

    best_acc = -1.0
    best_epoch = 0
    best_protos = protos.copy()
    lr = INIT_LR

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for idx in order:
            z = Z_tr[idx]
            # squared Euclidean distances
            dists = np.sum((protos - z) ** 2, axis=1)
            closest = int(np.argmin(dists))
            if closest == y_tr[idx]:
                protos[closest] += lr * (z - protos[closest])
            else:
                protos[closest] -= lr * (z - protos[closest])
        lr *= LR_DECAY

        # validate
        val_dists = ((protos[:, None, :] - Z_val[None, :, :]) ** 2).sum(axis=2)
        preds = val_dists.argmin(axis=0)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_protos = protos.copy()

    # --- retrain on all data for best_epoch ---
    mu_all = X.mean(axis=0).astype(np.float32)
    sd_all = X.std(axis=0).astype(np.float32)
    sd_all[sd_all == 0] = 1.0
    Z_all = ((X.astype(np.float32) - mu_all) / sd_all).astype(np.float32)

    protos = np.zeros((C, d), dtype=np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            protos[c] = Z_all[mask].mean(axis=0)
        else:
            protos[c] = rng.normal(size=d).astype(np.float32)

    lr = INIT_LR
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for idx in order:
            z = Z_all[idx]
            dists = np.sum((protos - z) ** 2, axis=1)
            closest = int(np.argmin(dists))
            if closest == y[idx]:
                protos[closest] += lr * (z - protos[closest])
            else:
                protos[closest] -= lr * (z - protos[closest])
        lr *= LR_DECAY

    # --- write weights.bin ---
    # format: magic, d, k(=d), C; mean[d], std[d]; then C prototypes: uint8 class + float32[d]
    magic = 0x4C565131  # "LVQ1"
    header = struct.pack("<4i", magic, d, d, C)
    body = mu_all.astype("<f4").tobytes() + sd_all.astype("<f4").tobytes()
    for c in range(C):
        body += struct.pack("<B", c) + protos[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq1 infer: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output record: 1 byte class.
 * Weights: magic, d, k(=d), C; mean[d], std[d]; C prototypes (uint8 class, float32[d]).
 * Inference: z = (x - mean)/std, find nearest prototype (squared Euclidean), output its class. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != k || d != 64 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 2L*d*4 + (long)C*(1 + d*4);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const unsigned char *proto_class = (const unsigned char *)(std + d);
    const float *proto_vec = (const float *)(proto_class + C);  // C * (1 + d*4) aligned? we packed tightly.

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld len %u != %d\n", i, len, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            const float *pv = proto_vec + (long)c * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) { float diff = z[j] - pv[j]; dist += diff * diff; }
            if (dist < best_dist) { best_dist = dist; best_class = proto_class[c]; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```