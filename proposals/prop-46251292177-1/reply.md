```hypothesis
Family: label-proto (LVQ prototype classifier). Why: Optdigits has non-linear boundaries; a few learned prototypes per class capture these with O(C*K*d) distance checks, far cheaper than k-NN. Failure: if dev accuracy ≤ 0.961 (label-linear) it does not justify the added complexity.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [1, 2, 3, 4]
ALPHA_CHOICES = [0.1, 0.05, 0.03]
EPOCHS_CHOICES = [10, 20, 30]
MAGIC = 0x544F5250  # 'PROT' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lvq_train(X, y, C, K, alpha, epochs, rng):
    n, d = X.shape
    protos = np.zeros((C, K, d), dtype=np.float32)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(K, len(idx)), replace=False)
        protos[c, :len(chosen)] = X[chosen]
        if len(chosen) < K:
            for k in range(len(chosen), K):
                protos[c, k] = protos[c, 0] + rng.normal(0, 0.01, d).astype(np.float32)
    flat = protos.reshape(-1, d)
    for ep in range(epochs):
        alpha_ep = alpha * (1.0 - ep / epochs)
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            yy = y[i]
            dists = np.sum((flat - x) ** 2, axis=1)
            best = int(np.argmin(dists))
            best_c, best_k = divmod(best, K)
            if best_c == yy:
                protos[best_c, best_k] += alpha_ep * (x - protos[best_c, best_k])
            else:
                protos[best_c, best_k] -= alpha_ep * (x - protos[best_c, best_k])
    return protos


def evaluate(X, y, protos):
    n, d = X.shape
    C, K, _ = protos.shape
    flat = protos.reshape(-1, d)
    correct = 0
    for i in range(n):
        dists = np.sum((flat - X[i]) ** 2, axis=1)
        best_c = int(np.argmin(dists)) // K
        if best_c == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    X = X_bytes.astype(np.float32)
    n = X.shape[0]
    split = int(n * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    for K in K_CHOICES:
        for alpha in ALPHA_CHOICES:
            for epochs in EPOCHS_CHOICES:
                protos = lvq_train(X_tr, y_tr, C, K, alpha, epochs, rng)
                acc = evaluate(X_va, y_va, protos)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (K, alpha, epochs)

    K, alpha, epochs = best_params
    rng = np.random.default_rng(SEED)  # reset for reproducible final training
    final_protos = lvq_train(X, y, C, K, alpha, epochs, rng)

    out = struct.pack("<4i", MAGIC, d, C, K) + final_protos.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || d != 64 || nw != 16 + 4L * (long)C * K * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        int best_c = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *p = protos + ((long)c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = (float)xi[j] - p[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = c;
                }
            }
        }
        unsigned char out = (unsigned char)best_c;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```