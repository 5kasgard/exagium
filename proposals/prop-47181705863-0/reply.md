```hypothesis
Family: label-elm (Extreme Learning Machine). Fixed random ReLU hidden layer (H=64) with ridge-regression output layer. Random projection expands 64 ordinal pixels into nonlinear space where digits become linearly separable. Deterministic (fixed seed), faster training than backprop MLP (closed-form output), same O(d·H + H·C) inference as label-mlp16. Fails if random features don't capture digit topology (dev accuracy < 0.96).
```
```python
"""label-elm: Extreme Learning Machine for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Fixed random first layer (seed 1), ReLU H=64, ridge regression output (lambda=1e-3).
Exported as per-byte lookup tables: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, struct, sys
import numpy as np

H = 64
SEED, LAMBDA = 1, 1e-3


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

    # Per-byte encoding parameters (all ordinal for optdigits)
    mu = np.zeros(d, np.float64)
    sd = np.zeros(d, np.float64)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu[j] = v.mean()
        sd[j] = v.std() or 1.0

    # Encoded design matrix Z (n x d)
    Z = ((X.astype(np.float64) - mu) / sd).astype(np.float32)

    # Fixed random first layer
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (d, H)) * np.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)

    # Hidden activations
    H_act = np.maximum(Z @ W1 + b1, 0, dtype=np.float32)  # n x H
    # Add bias column for ridge regression
    H_bias = np.hstack([H_act, np.ones((H_act.shape[0], 1), np.float32)])  # n x (H+1)

    # One-hot targets
    Y = np.zeros((len(y), C), np.float32)
    Y[np.arange(len(y)), y] = 1.0

    # Ridge regression: (H_bias^T H_bias + lambda I) W = H_bias^T Y
    A = H_bias.T @ H_bias
    A.flat[::H + 2] += LAMBDA  # add lambda to diagonal
    B = H_bias.T @ Y
    W2_bias = np.linalg.solve(A, B).astype(np.float32)  # (H+1) x C

    W2 = W2_bias[:H]
    b2 = W2_bias[H]

    # Build per-byte lookup tables T[j][v] = W1[j] * (v - mu[j]) / sd[j]
    T = np.empty((d, 256, H), np.float32)
    for j in range(d):
        scale = W1[j] / sd[j]  # H
        offset = -W1[j] * mu[j] / sd[j]  # H
        for v in range(256):
            T[j, v] = scale * v + offset

    # Pack weights
    magic = 0x454C4D31  # "ELM1"
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-elm inference: ./infer weights.bin in.rec N
 * Fixed random ReLU hidden layer + linear output. Weights format: magic 0x454C4D31, d, H, C;
 * float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            for (int c = 0; c < C; c++) sc[c] += ah * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```