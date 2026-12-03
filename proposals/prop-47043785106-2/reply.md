```hypothesis
Family: label-fm (Factorization Machine with rank-4 pairwise interactions).
Why: Adult has known feature interactions (education×occupation, marital-status×sex, capital-gain×hours) that linear models miss. FM captures all pairwise interactions with only O(k*d) extra params (k=4), adding ~1500 Ir/item over linear. Target: 0.860+ accuracy at ~1200 Ir/item.
Failure: If accuracy < 0.855 or Ir/item > 2000, the interaction benefit doesn't justify cost.
```
```python
"""Factorization Machine for tabular label tasks: linear + rank-k pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exported weights: int32 magic 0x464D4C31, d, k, C; float32 T_lin[d][256][C], b1[C], V[d][256][k], W_fm[C][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, L2_FM, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-4, 64, 600000, 100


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

    # Build per-feature encodings: list of (256, dim_j) matrices
    enc = []
    dims = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))
    total_dim = sum(dims)

    # Feature slices in the concatenated space
    slices = []
    off = 0
    for dim in dims:
        slices.append(slice(off, off + dim))
        off += dim

    # Initialize parameters
    # Linear: W1[total_dim, C], b1[C]
    W1 = (rng.uniform(-1, 1, (total_dim, C)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    # FM factors: V[K, total_dim]
    V = (rng.uniform(-1, 1, (K, total_dim)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    # FM class weights: W_fm[C, K]
    W_fm = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)

    params = [W1, b1, V, W_fm]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute encoded feature matrices for all samples: list of (n, dim_j)
    X_enc = [E[X[:, j]] for j, E in enumerate(enc)]  # each (n, dim_j)

    def softmax_grad(logits, y_idx):
        """logits: (n, C), y_idx: (n,). Returns grad (n, C)."""
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs.astype(np.float32) / len(y_idx)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X)))
    for _ in range(max_epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), BATCH):
            idx = order[s:s + BATCH]
            batch_size = len(idx)

            # Compute linear logits: (batch, C)
            lin = np.zeros((batch_size, C), np.float32)
            for j in range(d):
                lin += X_enc[j][idx] @ W1[slices[j]]

            lin += b1

            # Compute FM interactions per factor: (batch, K)
            S = np.zeros((batch_size, K), np.float32)  # sum of factors
            Q = np.zeros((batch_size, K), np.float32)  # sum of squared factors
            for j in range(d):
                Vj = V[:, slices[j]]  # (K, dim_j)
                # X_enc[j][idx] is (batch, dim_j)
                # contrib = X_enc[j][idx] @ Vj.T  -> (batch, K)
                contrib = X_enc[j][idx] @ Vj.T
                S += contrib
                Q += contrib * contrib

            inter = 0.5 * (S * S - Q)  # (batch, K)
            fm_part = inter @ W_fm.T   # (batch, C)
            logits = lin + fm_part

            # Gradients
            g = softmax_grad(logits, y[idx])  # (batch, C)

            # Linear gradients
            grad_W1 = np.zeros_like(W1)
            for j in range(d):
                grad_W1[slices[j]] = X_enc[j][idx].T @ g
            grad_b1 = g.sum(axis=0)

            # FM gradients
            # h = g @ W_fm  -> (batch, K)
            h = g @ W_fm  # (batch, K)
            # grad_V[f, slice_j] = sum_i h[i,f] * (S[i,f] - contrib[i,f]) * X_enc[j][i]
            grad_V = np.zeros_like(V)
            for j in range(d):
                Vj = V[:, slices[j]]  # (K, dim_j)
                contrib = X_enc[j][idx] @ Vj.T  # (batch, K)
                diff = (S[idx] - contrib) * h  # (batch, K)
                # diff.T @ X_enc[j][idx] -> (K, dim_j)
                grad_V[:, slices[j]] = diff.T @ X_enc[j][idx]

            grad_W_fm = g.T @ inter  # (C, K)

            # L2 regularization
            grad_W1 += L2 * W1
            grad_V += L2_FM * V
            grad_W_fm += L2_FM * W_fm

            grads = [grad_W1, grad_b1, grad_V, grad_W_fm]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights as lookup tables
    # T_lin[j][v][c] = E_j[v] @ W1[slice_j, c]  -> (d, 256, C)
    T_lin = np.zeros((d, 256, C), np.float32)
    for j in range(d):
        T_lin[j] = enc[j] @ W1[slices[j]]

    # V_table[j][v][f] = V[f, slice_j] @ E_j[v]  -> (d, 256, K)
    V_table = np.zeros((d, 256, K), np.float32)
    for j in range(d):
        Vj = V[:, slices[j]]  # (K, dim_j)
        # enc[j] is (256, dim_j), Vj is (K, dim_j) -> (enc[j] @ Vj.T) is (256, K)
        V_table[j] = enc[j] @ Vj.T

    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, K, C)
    out += T_lin.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += V_table.astype("<f4").tobytes()
    out += W_fm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (rank-k) for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    /* Expected size: 16 header + T_lin[d*256*C] + b1[C] + V_table[d*256*K] + W_fm[C*K] */
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * K + (long)C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *b1 = T_lin + (long)d * 256 * C;
    const float *V_table = b1 + C;
    const float *W_fm = V_table + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * K);
    float *Q = malloc(sizeof(float) * K);
    float *inter = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Linear part */
        for (int c = 0; c < C; c++) scores[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }

        /* FM part */
        for (int f = 0; f < K; f++) { S[f] = 0.0f; Q[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = V_table + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float val = v[f];
                S[f] += val;
                Q[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            inter[f] = 0.5f * (S[f] * S[f] - Q[f]);
        }
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            const float *w = W_fm + (long)c * K;
            for (int f = 0; f < K; f++) sum += w[f] * inter[f];
            scores[c] += sum;
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```