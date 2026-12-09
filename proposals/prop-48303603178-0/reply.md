```hypothesis
Family: label-spatial (linear model with 4-connected pairwise pixel products).
Why: Optdigits 8x8 pixels have strong local spatial structure; neighboring products capture strokes/curves that a flat linear model misses, while staying purely linear (fast inference).
Failure: If dev accuracy ≤ 0.9613 (label-linear) or CPU cost > 2× label-linear.
```

```python
"""label-spatial: linear model with 4-connected pairwise products for 8x8 vision.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x53504154, d=64, D=112, C=10; float32 tables T_in[d][256][C], T_dr[D][257][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53504154  # "SPAT"
D_IN, D_DR, C = 64, 112, 10  # input, derived (56 horiz + 56 vert), classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_derived(X):  # X: (n, 64) uint8
    n = X.shape[0]
    dr = np.empty((n, D_DR), dtype=np.uint16)
    idx = 0
    # horizontal pairs (row-major)
    for r in range(8):
        for c in range(7):
            dr[:, idx] = X[:, r*8 + c] * X[:, r*8 + c + 1]
            idx += 1
    # vertical pairs (row-major)
    for r in range(7):
        for c in range(8):
            dr[:, idx] = X[:, r*8 + c] * X[:, (r+1)*8 + c]
            idx += 1
    assert idx == D_DR
    return dr

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D_IN and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D_IN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Build derived features
    Xdr = build_derived(X)  # (n, 112) uint16, values 0..256
    # Combine for statistics
    Z_all = np.concatenate([X.astype(np.float64), Xdr.astype(np.float64)], axis=1)  # (n, 176)
    mu = Z_all.mean(axis=0)
    sd = Z_all.std(axis=0)
    sd[sd == 0] = 1.0

    # Encoding tables: E_in[64][256], E_dr[112][257]
    E_in = ((np.arange(256, dtype=np.float64)[:, None] - mu[:D_IN]) / sd[:D_IN]).T.astype(np.float32)  # (64, 256)
    E_dr = ((np.arange(257, dtype=np.float64)[:, None] - mu[D_IN:]) / sd[D_IN:]).T.astype(np.float32)  # (112, 257)

    # Build design matrix Z (n, 176)
    Z = np.empty((n, D_IN + D_DR), dtype=np.float32)
    for j in range(D_IN):
        Z[:, j] = E_in[j, X[:, j]]
    for k in range(D_DR):
        Z[:, D_IN + k] = E_dr[k, Xdr[:, k]]

    # Train linear softmax regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D_IN + D_DR, C)) * math.sqrt(6.0 / (D_IN + D_DR))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for p, gr in zip(params, [grad_W, grad_b]):
                m, v = state[params.index(p)]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Combine encodings with weights into lookup tables
    # T_in[64][256][C] = E_in[j][v] * W[j, c]
    T_in = np.einsum('jv,jc->jvc', E_in, W[:D_IN]).astype('<f4')
    # T_dr[112][257][C] = E_dr[k][v] * W[D_IN+k, c]
    T_dr = np.einsum('kv,kc->kvc', E_dr, W[D_IN:]).astype('<f4')
    bias = b.astype('<f4')

    # Write weights.bin
    header = struct.pack("<4i", MAGIC, D_IN, D_DR, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(T_in.tobytes())
        f.write(T_dr.tobytes())
        f.write(bias.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-spatial infer: ./infer weights.bin in.rec N
 * Input: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights: magic 0x53504154, d=64, D=112, C=10;
 *   T_in[d][256][C], T_dr[D][257][C], bias[C] (all float32 little-endian). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53504154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], D = (int)hd[2], C = (int)hd[3];
    if (d != 64 || D != 112 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)D * 257 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_in = (const float *)(hd + 4);
    const float *T_dr = T_in + (long)d * 256 * C;
    const float *bias = T_dr + (long)D * 257 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    unsigned char *xi = malloc(d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(xi, rec, d);

        // Initialize with bias
        for (int c = 0; c < C; c++) score[c] = bias[c];

        // Original features
        for (int j = 0; j < d; j++) {
            const float *t = T_in + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) score[c] += t[c];
        }

        // Derived features: horizontal then vertical pairs
        int idx = 0;
        // Horizontal (row-major)
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int v = xi[r*8 + c] * xi[r*8 + c + 1];
                const float *t = T_dr + ((long)idx * 257 + v) * C;
                for (int cl = 0; cl < C; cl++) score[cl] += t[cl];
                idx++;
            }
        }
        // Vertical (row-major)
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int v = xi[r*8 + c] * xi[(r+1)*8 + c];
                const float *t = T_dr + ((long)idx * 257 + v) * C;
                for (int cl = 0; cl < C; cl++) score[cl] += t[cl];
                idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```