```hypothesis
We propose a factorization machine family "label-fm" with rank 4. FMs model pairwise feature interactions via low-rank embeddings, which is highly effective for tabular data with mixed categorical/ordinal columns. It should beat label-linear (0.8524) on dev accuracy while staying faster than label-mlp16 (2325 Ir/item). If dev accuracy ≤ 0.8524 or Ir/item > 2500, the hypothesis fails.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports per-byte lookup tables: int32 magic 0x464D3130, d, C, R; float32 bias[C]; then for each column j: 256 * (C + R*C) floats (linear[C], emb[R*C] per byte)."""
import json, math, struct, sys

import numpy as np

R = 4                # factorization rank
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Build encoding matrices and compute feature dimension k
    enc = []
    col_start = []
    k = 0
    for j, t in enumerate(types):
        col_start.append(k)
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]          # (256, 1)
            enc.append(E)
            k += 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            k += len(vals)

    # Build design matrix Z (n, k)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # FM parameters: bias[C], W[k, C], V[k, R, C]
    bias = np.zeros(C, np.float32)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, R, C)) * math.sqrt(6.0 / (k * R))).astype(np.float32)
    params = [bias, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]                     # (b, k)
            yy = y[idx]                    # (b,)
            bsz = len(yy)

            # Forward pass
            linear = z @ W                 # (b, C)
            # interaction per class: 0.5 * ( (z @ V_c)^2 - (z^2) @ (V_c^2) )
            z2 = z * z
            inter = np.zeros((bsz, C), np.float32)
            for c in range(C):
                A = z @ V[:, :, c]         # (b, R)
                B = z2 @ (V[:, :, c] ** 2) # (b,)
                inter[:, c] = 0.5 * (np.sum(A * A, axis=1) - B)
            scores = bias + linear + inter  # (b, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_scores = (probs / bsz).astype(np.float32)   # (b, C)

            # Gradients
            grad_bias = grad_scores.sum(axis=0)                     # (C,)
            grad_W = z.T @ grad_scores + L2 * W                     # (k, C)
            grad_V = np.zeros_like(V)
            for c in range(C):
                g = grad_scores[:, c]                               # (b,)
                A = z @ V[:, :, c]                                  # (b, R)
                # dL/dA = g[:, None] * A
                dL_dA = g[:, None] * A                              # (b, R)
                # dL/dB = -0.5 * g
                dL_dB = -0.5 * g                                    # (b,)
                grad_V[:, :, c] = z.T @ dL_dA + (z2.T @ (dL_dB[:, None] * 2 * V[:, :, c])) + L2 * V[:, :, c]

            grads = [grad_bias, grad_W, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build per-byte lookup tables
    # For each column j, table[j][b] = linear[C] + emb[R*C] (emb stored as C vectors of R: emb[c*R + r])
    tables = []
    for j in range(d):
        E = enc[j]
        start = col_start[j]
        nfeat = E.shape[1]
        Wj = W[start:start + nfeat]          # (nfeat, C)
        Vj = V[start:start + nfeat]          # (nfeat, R, C)
        table = np.zeros((256, C + R * C), np.float32)
        for b in range(256):
            x = E[b]                          # (nfeat,)
            if np.any(x):
                lin = x @ Wj                  # (C,)
                table[b, :C] = lin
                # emb: for each class c, for each r: sum_f x_f * Vj[f, r, c]
                for c in range(C):
                    for r in range(R):
                        table[b, C + c * R + r] = np.dot(x, Vj[:, r, c])
        tables.append(table)

    # Write weights.bin
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<4i", magic, d, C, R)
    bias_bytes = bias.astype("<f4").tobytes()
    tables_bytes = np.stack(tables).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + bias_bytes + tables_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (argmax over C scores).
 * Weights format: int32 magic(0x464D3130), d, C, R; float32 bias[C]; then d * 256 * (C + R*C) floats. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], R = hd[3];
    if (C < 1 || C > 256 || R < 1 || R > 256 || d < 1 || d > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * d * 256 * (C + R * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *tables = bias + C;                     // d * 256 * (C + R*C) floats

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_sum = calloc(C, sizeof(float));
    float *emb_sum = calloc(C * R, sizeof(float));
    float *emb_sq_sum = calloc(C * R, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(lin_sum, 0, C * sizeof(float));
        memset(emb_sum, 0, C * R * sizeof(float));
        memset(emb_sq_sum, 0, C * R * sizeof(float));

        for (int j = 0; j < d; j++) {
            const float *table = tables + (long)j * 256 * (C + R * C);
            const float *entry = table + xi[j] * (C + R * C);
            for (int c = 0; c < C; c++) lin_sum[c] += entry[c];
            const float *emb = entry + C;
            for (int c = 0; c < C; c++) {
                for (int r = 0; r < R; r++) {
                    float v = emb[c * R + r];
                    emb_sum[c * R + r] += v;
                    emb_sq_sum[c * R + r] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int r = 0; r < R; r++) {
                float s = emb_sum[c * R + r];
                inter += s * s - emb_sq_sum[c * R + r];
            }
            scores[c] = bias[c] + lin_sum[c] + 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```