```hypothesis
Family: label-baglinear (bagged linear models). Bagging reduces variance of linear models on this small dataset, improving accuracy over a single linear model while keeping inference cost low (5x linear). If dev accuracy does not exceed label-linear by at least 0.5%, the ensemble is not beneficial.
```

```python
"""Bagged linear models for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes ordinal features by z-scoring on full train set.
Trains M=5 linear models on bootstrap samples (Adam, lr=3e-3, L2=1e-4, batch=64, epochs~100).
Exports: int32 magic 0x4241474C, d, M, C; then per-model float32 T[d][256][C] and b[C]."""
import json, math, struct, sys

import numpy as np

M = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Encoding on full training set (ordinal only for this task)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape  # k == d for ordinal

    all_W = []
    all_b = []
    for m in range(M):
        model_rng = np.random.default_rng(SEED + m + 1)
        idx = model_rng.choice(n, n, replace=True)
        Zm, ym = Z[idx], y[idx]

        W = (model_rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
        b = np.zeros(C, np.float32)
        m1, v1 = np.zeros_like(W), np.zeros_like(W)
        m2, v2 = np.zeros_like(b), np.zeros_like(b)
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
            order = model_rng.permutation(n)
            for s in range(0, n, BATCH):
                batch_idx = order[s:s + BATCH]
                z, yy = Zm[batch_idx], ym[batch_idx]
                S = z @ W + b
                S -= S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                grad_W = z.T @ g + L2 * W
                grad_b = g.sum(0)
                t += 1
                m1 = 0.9 * m1 + 0.1 * grad_W
                v1 = 0.999 * v1 + 0.001 * grad_W * grad_W
                m2 = 0.9 * m2 + 0.1 * grad_b
                v2 = 0.999 * v2 + 0.001 * grad_b * grad_b
                W -= LR * (m1 / (1 - 0.9 ** t)) / (np.sqrt(v1 / (1 - 0.999 ** t)) + 1e-8)
                b -= LR * (m2 / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
        all_W.append(W)
        all_b.append(b)

    # Build per-model lookup tables T = E @ W
    T_list = []
    for W in all_W:
        off, T = 0, []
        for E in enc:
            T.append((E.astype(np.float32) @ W[off:off + E.shape[1]]).astype(np.float32))
            off += E.shape[1]
        T_list.append(np.stack(T))  # shape (d, 256, C)

    # Write weights file
    magic = 0x4241474C  # "BAGL"
    header = struct.pack("<4i", magic, d, M, C)
    body = bytearray()
    for m in range(M):
        body += T_list[m].astype("<f4").tobytes()
        body += all_b[m].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Bagged linear models for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x4241474C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (C < 1 || C > 256 || M < 1 || M > 100) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + (long)M * ((long)d * 256 * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *base = (const float *)(hd + 4);
    const float **T = malloc(M * sizeof(float *));
    const float **b = malloc(M * sizeof(float *));
    const float *ptr = base;
    for (int m = 0; m < M; m++) {
        T[m] = ptr;
        ptr += (long)d * 256 * C;
        b[m] = ptr;
        ptr += C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        for (int m = 0; m < M; m++) {
            for (int c = 0; c < C; c++) scores[c] += b[m][c];
            for (int j = 0; j < d; j++) {
                const float *t = T[m] + ((long)j * 256 + xi[j]) * C;
                for (int c = 0; c < C; c++) scores[c] += t[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```