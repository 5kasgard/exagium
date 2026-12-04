```hypothesis
label-pegasos: Pegasos multiclass SVM (Crammer-Singer) with per-byte z-scored ordinal encoding.
Hinge loss + 1/(λt) schedule regularizes better than logistic regression for 8×8 digit counts.
Same lookup-table export as label-linear (H=0) ⇒ identical inference speed.
Fails if dev accuracy ≤ 0.9613 or weights non-deterministic.
```
```python
"""Pegasos multiclass SVM for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Ordinal features z-scored per training set. Crammer-Singer multiclass SVM.
Pegasos primal SGD: eta = 1/(lambda*t), weight decay, deterministic seed 1.
Exports label-linear compatible format (H=0): magic, d, 0, C; T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LAM = 1e-4
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # z-score parameters for ordinal features
    mu = np.zeros(d, dtype=np.float64)
    sd = np.ones(d, dtype=np.float64)
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X_bytes[:, j].astype(np.float64)
            mu[j] = v.mean()
            sd[j] = v.std() or 1.0

    # transformed features (n, d)
    Z = ((X_bytes.astype(np.float64) - mu) / sd).astype(np.float32)
    n = Z.shape[0]

    # weights
    W = np.zeros((d, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Pegasos training
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in order:
            t += 1
            eta = 1.0 / (LAM * t)
            decay = 1.0 - eta * LAM
            W *= decay
            b *= decay

            z = Z[i]
            scores = b + z @ W
            y_true = int(y[i])

            # max over c != y_true
            sy = scores[y_true]
            scores[y_true] = -np.inf
            y_hat = int(np.argmax(scores))
            scores[y_true] = sy

            margin = 1.0 + scores[y_hat] - scores[y_true]
            if margin > 0:
                W[:, y_true] += eta * z
                W[:, y_hat] -= eta * z
                b[y_true] += eta
                b[y_hat] -= eta

    # build lookup tables T[j][v][c] = ((v - mu_j)/sd_j) * W[j, c]
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        if types[j] == "ordinal":
            vals = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]
            T[j, :, :] = vals[:, None] * W[j, None, :]

    # export: magic, d, H=0, C; T[d][256][C]; b1[C]
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```