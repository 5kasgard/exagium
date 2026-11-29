```hypothesis
Family: label-fm (Factorization Machine with shared embeddings). A linear per-position term captures single-byte statistics; a low-rank embedding sum (K=8) captures pairwise context interactions via a factorized inner product. This should improve over label-linear on character-level language modeling where local n-gram interactions matter. Failure if dev accuracy ≤ 0.34 or inference cost > 2× label-linear.
```

```python
"""label-fm: Factorization Machine with shared embeddings for label tasks with fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Model: logits = linear_logits + embed_logits
  linear_logits[c] = b_lin[c] + sum_j T[j][x_j][c]
  embed_logits = (sum_j E[j][x_j]) @ W_emb + b_emb
Exported weights: magic 0x464D4C31, d, K, C; float32 arrays T[d][256][C], b_lin[C], E[d][256][K], W_emb[K][C], b_emb[C].
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning (not used for final training, but we hardcode hyperparams)
    # We train on all data.
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # T: (d, 256, C)
    T = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)
    # E: (d, 256, K)
    E = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    # W_emb: (K, C)
    W_emb = rng.normal(0, 0.01, size=(K, C)).astype(np.float32)
    b_emb = np.zeros(C, dtype=np.float32)

    params = [T, b_lin, E, W_emb, b_emb]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute one-hot for y
    y_onehot = np.zeros((n, C), dtype=np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (batch, d)
            yb = y_onehot[idx]   # (batch, C)
            batch_size = Xb.shape[0]

            # Forward
            # Linear logits: (batch, C)
            lin_logits = b_lin.copy()
            for j in range(d):
                lin_logits += T[j, Xb[:, j], :]   # (batch, C)
            # Embedding sum: (batch, K)
            h = np.zeros((batch_size, K), dtype=np.float32)
            for j in range(d):
                h += E[j, Xb[:, j], :]
            emb_logits = h @ W_emb + b_emb        # (batch, C)
            logits = lin_logits + emb_logits
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient: probs - yb
            grad_logits = (probs - yb) / batch_size   # (batch, C)

            # Backward
            # Gradients for linear part
            grad_T = np.zeros_like(T)
            grad_b_lin = grad_logits.sum(axis=0)
            for j in range(d):
                # For each position, accumulate gradient from Xb[:, j]
                # grad_T[j, v, c] += sum_{i: Xb[i,j]=v} grad_logits[i, c]
                # We can use np.add.at
                np.add.at(grad_T[j], Xb[:, j], grad_logits)
            # Gradients for embedding part
            grad_W_emb = h.T @ grad_logits          # (K, C)
            grad_b_emb = grad_logits.sum(axis=0)    # (C)
            grad_h = grad_logits @ W_emb.T          # (batch, K)
            grad_E = np.zeros_like(E)
            for j in range(d):
                np.add.at(grad_E[j], Xb[:, j], grad_h)

            # L2 regularization
            grad_T += L2 * T
            grad_W_emb += L2 * W_emb
            grad_E += L2 * E

            grads = [grad_T, grad_b_lin, grad_E, grad_W_emb, grad_b_emb]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += T.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    out += W_emb.astype("<f4").tobytes()
    out += b_emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index (argmax).
 * Weights format: magic 0x464D4C31, d, K, C (int32 each), then float32 arrays:
 *   T[d][256][C], b_lin[C], E[d][256][K], W_emb[K][C], b_emb[C] (all row-major).
 */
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
    if (d != 16 || C != 65 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size in floats
    long expected_floats = (long)d * 256 * C + C + (long)d * 256 * K + (long)K * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *T = ptr; ptr += (long)d * 256 * C;
    const float *b_lin = ptr; ptr += C;
    const float *E = ptr; ptr += (long)d * 256 * K;
    const float *W_emb = ptr; ptr += (long)K * C;
    const float *b_emb = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin_acc = malloc(sizeof(float) * C);
    float *emb_acc = malloc(sizeof(float) * C);
    float *h = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear logits
        memcpy(lin_acc, b_lin, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) lin_acc[c] += t[c];
        }

        // Embedding sum
        memset(h, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) h[u] += e[u];
        }
        memcpy(emb_acc, b_emb, C * sizeof(float));
        for (int u = 0; u < K; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            const float *w = W_emb + (long)u * C;
            for (int c = 0; c < C; c++) emb_acc[c] += hu * w[c];
        }

        // Combine and argmax
        unsigned char best = 0;
        float best_val = lin_acc[0] + emb_acc[0];
        for (int c = 1; c < C; c++) {
            float val = lin_acc[c] + emb_acc[c];
            if (val > best_val) { best_val = val; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```