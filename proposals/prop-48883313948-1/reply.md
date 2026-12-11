```hypothesis
Family: label-moe-linear (Mixture of Linear Experts). 
Why: Kneser-Ney is a strong interpolated n-gram; a mixture of position-specific linear experts with a learned gate can model distinct linguistic regimes (e.g., start-of-line, mid-word, punctuation) that a single linear model or fixed interpolation cannot. Each expert is a fast linear model on the same one-hot features; the gate is a linear model that selects experts per context. 
Failure signal: dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 2× label-linear.
```

```python
"""Mixture of Linear Experts for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: E experts, each a linear model on per-position one-hot features (like label-linear).
Gate: linear model on same features, outputs E logits -> softmax weights.
Output logits = weighted sum of expert logits. Trained jointly with Adam.
Exported as lookup tables: magic 0x4D4F4531, d, E, C; float32 T_gate[d][256][E], b_gate[E];
for each expert: T_exp[e][d][256][C], b_exp[e][C].
"""
import json, math, struct, sys

import numpy as np

E = 4          # number of experts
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Build one-hot encoding per position (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            mat = np.zeros((256, len(vals)), np.float32)
            mat[vals, np.arange(len(vals))] = 1.0
            enc.append(mat)
    # Feature dimension per position
    dims = [e.shape[1] for e in enc]
    K = sum(dims)  # total one-hot features

    # Parameters: gate (K, E), experts (E, K, C)
    W_gate = (rng.uniform(-1, 1, (K, E)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_gate = np.zeros(E, np.float32)
    W_exp = (rng.uniform(-1, 1, (E, K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_exp = np.zeros((E, C), np.float32)

    params = [W_gate, b_gate, W_exp, b_exp]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute one-hot feature matrix Z (n, K)
    Z = np.concatenate([E_j[X[:, j]] for j, E_j in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, K)
            yy = y[idx]         # (B,)

            # Forward
            gate_logits = z @ W_gate + b_gate                # (B, E)
            gate_max = gate_logits.max(axis=1, keepdims=True)
            gate_exp = np.exp(gate_logits - gate_max)
            gate = gate_exp / gate_exp.sum(axis=1, keepdims=True)   # (B, E)

            exp_logits = z @ W_exp.transpose(1, 0, 2) + b_exp   # (B, K) @ (K, E, C) -> (B, E, C)
            # Weighted sum over experts
            logits = (gate[:, :, None] * exp_logits).sum(axis=1)   # (B, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits_s = np.exp(logits - logits_max)
            probs = exp_logits_s / exp_logits_s.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)     # (B, C)

            # Gradients wrt exp_logits and gate
            grad_exp_logits = gate[:, :, None] * grad_logits[:, None, :]   # (B, E, C)
            grad_gate = (exp_logits * grad_logits[:, None, :]).sum(axis=2) # (B, E)

            # Backprop to W_exp, b_exp
            # W_exp shape (E, K, C), but we stored as (E, K, C). z (B, K)
            # grad_W_exp[e] = z.T @ grad_exp_logits[:, e, :] + L2 * W_exp[e]
            grad_W_exp = np.zeros_like(W_exp)
            for e in range(E):
                grad_W_exp[e] = z.T @ grad_exp_logits[:, e, :] + L2 * W_exp[e]
            grad_b_exp = grad_exp_logits.sum(axis=0) + L2 * b_exp   # (E, C)

            # Backprop to W_gate, b_gate
            grad_W_gate = z.T @ grad_gate + L2 * W_gate
            grad_b_gate = grad_gate.sum(axis=0) + L2 * b_gate

            grads = [grad_W_gate, grad_b_gate, grad_W_exp, grad_b_exp]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export as per-position lookup tables (like label-linear)
    # Gate tables: T_gate[d][256][E]
    T_gate = []
    off = 0
    for j in range(d):
        dim = dims[j]
        W_slice = W_gate[off:off+dim]   # (dim, E)
        E_j = enc[j]                    # (256, dim)
        T_gate.append(E_j @ W_slice)    # (256, E)
        off += dim
    T_gate = np.stack(T_gate).astype(np.float32)   # (d, 256, E)

    # Expert tables: T_exp[E][d][256][C]
    T_exp = []
    for e in range(E):
        off = 0
        T_exp_e = []
        for j in range(d):
            dim = dims[j]
            W_slice = W_exp[e, off:off+dim]   # (dim, C)
            E_j = enc[j]
            T_exp_e.append(E_j @ W_slice)     # (256, C)
            off += dim
        T_exp.append(np.stack(T_exp_e))       # (d, 256, C)
    T_exp = np.stack(T_exp).astype(np.float32)   # (E, d, 256, C)

    # Pack weights
    # magic, d, E, C
    out = struct.pack("<4i", 0x4D4F4531, d, E, C)
    # Gate tables and bias
    out += T_gate.astype("<f4").tobytes()
    out += b_gate.astype("<f4").tobytes()
    # Expert tables and biases
    out += T_exp.astype("<f4").tobytes()
    out += b_exp.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Mixture of Linear Experts inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights format: magic 0x4D4F4531, d, E, C;
 * float32 T_gate[d][256][E], b_gate[E];
 * float32 T_exp[E][d][256][C], b_exp[E][C].
 * All little-endian. */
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
    if (nw < 16 || hd[0] != 0x4D4F4531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || E < 1 || E > 16) { fprintf(stderr, "bad params\n"); return 3; }

    // Expected weight size:
    // 16 header + d*256*E*4 (T_gate) + E*4 (b_gate) + E*d*256*C*4 (T_exp) + E*C*4 (b_exp)
    long expected = 16
        + (long)d * 256 * E * 4
        + (long)E * 4
        + (long)E * d * 256 * C * 4
        + (long)E * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T_gate = p; p += (long)d * 256 * E;
    const float *b_gate = p; p += E;
    const float *T_exp = p; p += (long)E * d * 256 * C;
    const float *b_exp = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate buffers
    float *gate_acc = malloc(sizeof(float) * E);
    float *exp_logits = malloc(sizeof(float) * E * C);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Gate accumulation
        for (int e = 0; e < E; e++) gate_acc[e] = b_gate[e];
        for (int j = 0; j < d; j++) {
            const float *t = T_gate + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) gate_acc[e] += t[e];
        }
        // Softmax gate
        float max_gate = gate_acc[0];
        for (int e = 1; e < E; e++) if (gate_acc[e] > max_gate) max_gate = gate_acc[e];
        float sum_gate = 0.0f;
        for (int e = 0; e < E; e++) {
            gate_acc[e] = expf(gate_acc[e] - max_gate);
            sum_gate += gate_acc[e];
        }
        for (int e = 0; e < E; e++) gate_acc[e] /= sum_gate;

        // Expert logits accumulation
        for (int e = 0; e < E; e++) {
            for (int c = 0; c < C; c++) exp_logits[e * C + c] = b_exp[e * C + c];
        }
        for (int j = 0; j < d; j++) {
            for (int e = 0; e < E; e++) {
                const float *t = T_exp + ((long)e * d * 256 + (long)j * 256 + xi[j]) * C;
                for (int c = 0; c < C; c++) exp_logits[e * C + c] += t[c];
            }
        }

        // Weighted sum of expert logits
        for (int c = 0; c < C; c++) logits[c] = 0.0f;
        for (int e = 0; e < E; e++) {
            float w = gate_acc[e];
            for (int c = 0; c < C; c++) logits[c] += w * exp_logits[e * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(gate_acc); free(exp_logits); free(logits);
    return 0;
}
```