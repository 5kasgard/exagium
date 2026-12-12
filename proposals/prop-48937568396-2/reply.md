```hypothesis
A factorization machine with a linear component (FM+Linear) will capture pairwise feature interactions
that the linear model misses, improving accuracy on this tabular task. Using a small embedding dimension
(k=8) keeps inference fast (O(d·k) per item) and the model size modest. If it does not beat label-linear
on dev accuracy, the cause is likely insufficient capacity or overfitting on the 26k training rows.
```
```python
"""Factorization Machine + Linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C4E, d, k, C, D; float32 linear_table[d][256][C], b_lin[C],
         V0[d][256][k], V1[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build linear encodings exactly like label-linear
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    D = sum(E.shape[1] for E in enc)

    # Parameters
    W_lin = np.zeros((D, C), np.float32)
    b_lin = np.zeros(C, np.float32)
    V = [rng.normal(0, 0.01, (d, 256, K)).astype(np.float32) for _ in range(C)]

    params = [W_lin, b_lin, V[0], V[1]]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute encoded X for linear part
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = X.shape[0]

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            xb = X[idx]  # (B, d)

            # Linear logits
            lin = z @ W_lin + b_lin  # (B, C)

            # FM logits for each class
            fm = np.zeros((len(yy), C), np.float32)
            for c in range(C):
                Vc = V[c]  # (d, 256, K)
                # Gather embeddings: (B, d, K)
                emb = Vc[xb]  # advanced indexing
                sum_v = emb.sum(axis=1)          # (B, K)
                sum_v2 = (emb * emb).sum(axis=1) # (B, K)
                fm[:, c] = 0.5 * ((sum_v * sum_v - sum_v2).sum(axis=1))

            logits = lin + fm
            g = softmax_grad(logits, yy)  # (B, C)

            # Gradients for linear part
            grad_W_lin = z.T @ g + L2 * W_lin
            grad_b_lin = g.sum(axis=0)

            # Gradients for FM embeddings
            grad_V = []
            for c in range(C):
                gc = g[:, c:c+1]  # (B, 1)
                Vc = V[c]
                emb = Vc[xb]  # (B, d, K)
                sum_v = emb.sum(axis=1, keepdims=True)  # (B, 1, K)
                # dL/dV = gc * (sum_v - emb)  (broadcast over d)
                dV = gc[:, :, None] * (sum_v - emb)  # (B, d, K)
                # Aggregate over batch
                grad_Vc = np.zeros_like(Vc)
                np.add.at(grad_Vc, xb, dV)
                grad_Vc += L2 * Vc
                grad_V.append(grad_Vc.astype(np.float32))

            grads = [grad_W_lin, grad_b_lin, grad_V[0], grad_V[1]]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build linear lookup tables: for each feature j and value 0..255, contribution to linear logits
    lin_table = np.zeros((d, 256, C), np.float32)
    off = 0
    for j, E in enumerate(enc):
        lin_table[j] = (E.astype(np.float32) @ W_lin[off:off + E.shape[1]])
        off += E.shape[1]

    # Pack weights
    magic = 0x464D4C4E
    out = struct.pack("<5i", magic, d, K, C, D)
    out += lin_table.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    for c in range(C):
        out += V[c].astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine + Linear for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax of two logits). */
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
    if (nw < 20 || hd[0] != 0x464D4C4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], D = hd[4];
    if (C != 2 || K < 1 || K > 256 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * C * 4
        + (size_t)C * 4
        + (size_t)C * d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin_table = (const float *)(hd + 5);
    const float *b_lin = lin_table + (size_t)d * 256 * C;
    const float *V0 = b_lin + C;
    const float *V1 = V0 + (size_t)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[256], sum_v2[256];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Linear part */
        logits[0] = b_lin[0];
        logits[1] = b_lin[1];
        for (int j = 0; j < d; j++) {
            const float *t = lin_table + ((size_t)j * 256 + xi[j]) * C;
            logits[0] += t[0];
            logits[1] += t[1];
        }

        /* FM part for each class */
        for (int c = 0; c < 2; c++) {
            const float *Vc = c ? V1 : V0;
            memset(sum_v, 0, K * sizeof(float));
            memset(sum_v2, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                const float *v = Vc + ((size_t)j * 256 + xi[j]) * K;
                for (int u = 0; u < K; u++) {
                    float val = v[u];
                    sum_v[u] += val;
                    sum_v2[u] += val * val;
                }
            }
            float fm = 0.0f;
            for (int u = 0; u < K; u++) {
                fm += sum_v[u] * sum_v[u] - sum_v2[u];
            }
            logits[c] += 0.5f * fm;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```