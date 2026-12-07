```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong feature interactions (education×occupation, age×hours-per-week, marital×relationship) that linear models miss. A degree-2 FM with k=4 shared factors per class captures all pairwise interactions in O(d·k) inference time. With k=4, C=2, d=14, it adds ~28K params (112 KB) and ~112 multiply-adds/item over label-linear. If dev accuracy ≤ 0.8524 at similar Ir/item, interactions don't help or k=4 underfits.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes per-byte like label-linear, adds degree-2 FM
with k factors per class. Exports per-byte lookup tables: magic 0x464D3101, d, k, C; float32 T[d][256][C],
b1[C], V[d][256][C][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 50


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

    # Build per-byte encoding matrices (same as label-linear)
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # 256 x 1
            enc.append(E)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))
    k_total = sum(dims)

    # Parameters: W1[k_total, C], b1[C], V1[k_total, C, K]
    W1 = np.zeros((k_total, C), np.float32)
    b1 = np.zeros(C, np.float32)
    V1 = (rng.normal(0, 0.01, (k_total, C, K)) * math.sqrt(2.0 / k_total)).astype(np.float32)
    params = [W1, b1, V1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute expanded feature matrix Z (n x k_total)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    Z2 = Z * Z
    n = Z.shape[0]

    # Column sums of Z^2 for FM gradient (constant)
    Z2_colsum = Z2.sum(axis=0)  # (k_total,)

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, z2, yy = Z[idx], Z2[idx], y[idx]
            B = z.shape[0]

            # Linear part
            lin = z @ W1 + b1  # (B, C)

            # FM interaction per class
            inter = np.zeros((B, C), np.float32)
            s_f = np.zeros((B, C, K), np.float32)  # for backward
            for c in range(C):
                for f in range(K):
                    v = V1[:, c, f]
                    s = z @ v  # (B,)
                    s_f[:, c, f] = s
                    inter[:, c] += 0.5 * (s * s - z2 @ (v * v))

            logits = lin + inter
            g = softmax_grad(logits, yy)  # (B, C)

            # Gradients
            gW1 = z.T @ g + L2 * W1
            gb1 = g.sum(axis=0)
            gV1 = np.zeros_like(V1)

            for c in range(C):
                gc = g[:, c]  # (B,)
                # Linear already done
                for f in range(K):
                    v = V1[:, c, f]
                    s = s_f[:, c, f]
                    # dL/dV = Z^T (gc * s) - v * (Z^2)^T gc
                    gV1[:, c, f] = z.T @ (gc * s) - v * (z2.T @ gc) + L2 * v

            grads = [gW1, gb1, gV1]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export per-byte lookup tables
    # T[j][v][c] = sum_m enc[j][v][m] * W1[m, c]
    # V[j][v][c][f] = sum_m enc[j][v][m] * V1[m, c, f]
    T = np.zeros((d, 256, C), np.float32)
    V = np.zeros((d, 256, C, K), np.float32)
    off = 0
    for j in range(d):
        dim = dims[j]
        Ej = enc[j]  # 256 x dim
        T[j] = (Ej @ W1[off:off+dim]).astype(np.float32)
        for c in range(C):
            for f in range(K):
                V[j, :, c, f] = (Ej @ V1[off:off+dim, c, f]).astype(np.float32)
        off += dim

    # Pack: magic, d, K, C; T[d*256*C]; b1[C]; V[d*256*C*K]
    magic = 0x464D3101
    out = struct.pack("<4i", magic, d, K, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (argmax). Format: magic 0x464D3101, d, k, C;
 * float32 T[d][256][C], b1[C], V[d][256][C][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3101) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 16L
        + 4L * d * 256 * C           // T
        + 4L * C                     // b1
        + 4L * d * 256 * C * K;      // V
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;
    const float *V = b1 + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *s_f = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float lin = b1[c];
            for (int j = 0; j < d; j++) lin += T[((long)j * 256 + xi[j]) * C + c];
            scores[c] = lin;
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float sum = 0.0f, sum_sq = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = V[(((long)j * 256 + xi[j]) * C + c) * K + f];
                    sum += v;
                    sum_sq += v * v;
                }
                inter += 0.5f * (sum * sum - sum_sq);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```