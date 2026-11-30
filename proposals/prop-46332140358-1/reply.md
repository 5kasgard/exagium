```hypothesis
Family: label-lvq (Learning Vector Quantization with multiple prototypes per class).
Why: LVQ adapts prototypes per class to capture multi-modal distributions in the 8x8 digit space, improving over a single linear boundary per class while keeping inference extremely cheap (only P*d distance calculations). With P=30 (3 per class) it should beat label-linear (0.9613) and approach label-mlp16 (0.9770) at lower cost.
Failure: If the optimal prototype count is high, inference cost rises; if the data is linearly separable, LVQ may not surpass linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
M_CHOICES = [1, 2, 3, 4]
EPOCHS_CHOICES = [30, 50, 70]
ALPHA_INIT = 0.1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def lvq_train(X, y, M, epochs, alpha_init, seed):
    n, d = X.shape
    C = len(np.unique(y))
    rng = np.random.default_rng(seed)
    prototypes = []
    proto_classes = []
    for c in range(C):
        class_mask = (y == c)
        class_mean = X[class_mask].mean(axis=0)
        prototypes.append(class_mean)
        proto_classes.append(c)
        for m in range(1, M):
            noise = rng.normal(0, 0.01, size=d)
            prototypes.append(class_mean + noise)
            proto_classes.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)
    proto_classes = np.array(proto_classes, dtype=np.int32)
    P = prototypes.shape[0]

    for epoch in range(epochs):
        alpha = alpha_init * (1 - epoch / epochs)
        order = rng.permutation(n)
        for idx in order:
            x = X[idx]
            y_true = y[idx]
            diffs = prototypes - x
            dists = np.sum(diffs * diffs, axis=1)
            nearest = np.argmin(dists)
            c_nearest = proto_classes[nearest]
            if c_nearest == y_true:
                prototypes[nearest] += alpha * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= alpha * (x - prototypes[nearest])
    return prototypes, proto_classes


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    X = X.astype(np.float32)
    n = X.shape[0]
    tune_size = n // 5
    X_main, X_tune = X[:-tune_size], X[-tune_size:]
    y_main, y_tune = y[:-tune_size], y[-tune_size:]

    X_main_std, mean, std = standardize(X_main)
    X_tune_std = (X_tune - mean) / std

    best_acc = -1
    best_M = 1
    best_epochs = 30
    for M in M_CHOICES:
        for epochs in EPOCHS_CHOICES:
            prototypes, proto_classes = lvq_train(X_main_std, y_main, M, epochs, ALPHA_INIT, SEED)
            diffs = prototypes[:, np.newaxis, :] - X_tune_std[np.newaxis, :, :]
            dists = np.sum(diffs * diffs, axis=2)
            nearest = np.argmin(dists, axis=0)
            preds = proto_classes[nearest]
            acc = np.mean(preds == y_tune)
            if acc > best_acc:
                best_acc = acc
                best_M = M
                best_epochs = epochs

    X_full_std, mean_full, std_full = standardize(X)
    prototypes, proto_classes = lvq_train(X_full_std, y, best_M, best_epochs, ALPHA_INIT, SEED)

    P = prototypes.shape[0]
    magic = 0x4C565131  # 'LVQ1'
    out = struct.pack("<4i", magic, d, C, P)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    out += proto_classes.astype("<u1").tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    if (d <= 0 || C <= 0 || C > 256 || P <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*d + 4L*d + 4L*P*d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    float *mean = (float *)(wb + 16);
    float *std = mean + d;
    float *prototypes = (float *)(std + d);
    unsigned char *proto_class = (unsigned char *)(prototypes + P*d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(sizeof(float) * d);
    float *dists = malloc(sizeof(float) * P);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float val = (float)xi[j];
            float s = std[j];
            x_std[j] = (val - mean[j]) / (s != 0.0f ? s : 1.0f);
        }
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *proto = prototypes + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = x_std[j] - proto[j];
                dist += diff * diff;
            }
            dists[p] = dist;
        }
        int best_p = 0;
        for (int p = 1; p < P; p++) {
            if (dists[p] < dists[best_p]) best_p = p;
        }
        unsigned char best = proto_class[best_p];
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```