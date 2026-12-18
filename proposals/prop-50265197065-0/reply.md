```hypothesis
Family: label-rff (Random Fourier Features + linear classifier). 
Why: Optdigits pixels (0..16) benefit from RBF-like non-linearities; RFF approximates an RBF kernel with a fixed random projection followed by cosine, then a trained linear layer. This differs from MLP (learned hidden weights), GBDT (trees), k-NN (exemplars), and linear (no non-linearity). 
Failure signal: If dev accuracy ≤ 0.979 (gbdt) or instructions/item ≥ 20000 (2× linear), the family does not improve the Pareto frontier.
```

```python
import json, math, struct, sys

import numpy as np

D = 256
GAMMA = 0.05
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
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)

    # Normalize pixels 0..16 to [0,1]
    X_norm = X.astype(np.float32) / 16.0

    # Fixed RFF parameters
    W_rff = rng.normal(0, math.sqrt(GAMMA), size=(d, D)).astype(np.float32)
    b_rff = rng.uniform(0, 2 * math.pi, size=D).astype(np.float32)
    scale = math.sqrt(2.0 / D)

    # RFF features
    Z = np.cos(X_norm @ W_rff + b_rff) * scale  # (n, D)

    # Linear classifier on RFF features
    n, k = Z.shape
    W2 = np.zeros((k, C), np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            S = z @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)

            grads = [z.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save: magic, d, D, C, gamma, W_rff[d*D], b_rff[D], W2[D*C], b2[C]
    magic = 0x52464631  # 'RFF1'
    out = struct.pack("<4if", magic, d, D, C, GAMMA)
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    float gamma = *(float *)(hd + 4);
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    size_t expected = 20 + 4L * ((long)d * D + D + (long)D * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *W_rff = (const float *)(wb + 20);
    const float *b_rff = W_rff + (long)d * D;
    const float *W2 = b_rff + D;
    const float *b2 = W2 + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * D);
    float *s = malloc(sizeof(float) * C);
    float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < D; j++) {
            float sum = b_rff[j];
            for (int ii = 0; ii < d; ii++) {
                sum += (xi[ii] / 16.0f) * W_rff[(long)ii * D + j];
            }
            z[j] = cosf(sum) * scale;
        }

        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int j = 0; j < D; j++) {
            float zj = z[j];
            for (int c = 0; c < C; c++) s[c] += zj * W2[(long)j * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```