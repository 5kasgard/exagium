```hypothesis
The averaged perceptron often matches or beats logistic regression on ordinal features with no tuning, while sharing the exact same O(d·C) inference cost as the linear family. On optdigits (64 ordinal pixels 0–16), 20 epochs of averaged perceptron should exceed 96.1% dev accuracy at ~5k Ir/item. Failure: if dev accuracy ≤ label-linear, the family adds no value.
```
```python
"""Averaged Perceptron for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports in label-linear format (magic 0x54424C31)."""
import json, struct, sys

import numpy as np

SEED = 1
EPOCHS = 20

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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Normalize ordinal features (all features are ordinal for optdigits)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float64) - mu) / sd).astype(np.float32)  # (n, d)

    # Averaged Perceptron
    W = np.zeros((C, d), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    W_avg = np.zeros((C, d), dtype=np.float64)
    b_avg = np.zeros(C, dtype=np.float64)
    count = 0

    for _ in range(EPOCHS):
        order = rng.permutation(len(y))
        for idx in order:
            x = Z[idx]
            y_true = y[idx]
            scores = x @ W.T + b
            y_pred = int(np.argmax(scores))
            if y_pred != y_true:
                W[y_true] += x
                W[y_pred] -= x
                b[y_true] += 1.0
                b[y_pred] -= 1.0
            count += 1
            W_avg += W
            b_avg += b

    W_final = (W_avg / count).astype(np.float32)  # (C, d)
    b_final = (b_avg / count).astype(np.float32)  # (C,)

    # Export in label-linear format: magic, d, H=0, C
    # T[d][256][C], b1[C]
    T_list = []
    for j in range(d):
        norm_vals = ((np.arange(256, dtype=np.float64) - mu[j]) / sd[j]).astype(np.float32)  # (256,)
        w_j = W_final[:, j]  # (C,)
        T_j = norm_vals[:, np.newaxis] * w_j[np.newaxis, :]  # (256, C)
        T_list.append(T_j)

    T_stack = np.stack(T_list, axis=0).astype("<f4")  # (d, 256, C)
    b1 = b_final.astype("<f4")

    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T_stack.tobytes()
    out += b1.tobytes()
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