```hypothesis
Family: label-mlp-gated (two-layer MLP with SwiGLU-style gating on first layer).
Why: Gated linear units (val * sigmoid(gate)) model feature interactions more expressively than ReLU at similar parameter count, and the per-byte lookup tables keep inference fast. The Adult task has mixed ordinal/categorical features where gating can learn soft feature selection.
Failure signal: If dev accuracy ≤ 0.8664 (label-gbdt) or instructions/item exceed 2000, the gating overhead isn't justified.
```
```python
"""label-mlp-gated: two-layer MLP with gated first layer (SwiGLU-style).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x474D4C31, d, H1, H2, C; float32 tables:
  T_val[d][256][H1], T_gate[d][256][H1], b_val[H1], b_gate[H1],
  W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

H1, H2 = 64, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encoding matrices exactly like label-linear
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
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Initialize parameters
    W_val = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    W_gate = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b_val = np.zeros(H1, np.float32)
    b_gate = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W_val, W_gate, b_val, b_gate, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)

            # Forward
            val = z @ W_val + b_val
            gate = z @ W_gate + b_gate
            sig_gate = sigmoid(gate)
            h1 = val * sig_gate
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            g_logits = (probs / m).astype(np.float32)

            # Backward
            g_W3 = h2.T @ g_logits + L2 * W3
            g_b3 = g_logits.sum(0)
            g_h2 = g_logits @ W3.T
            g_a2 = g_h2 * (a2 > 0)
            g_W2 = h1.T @ g_a2 + L2 * W2
            g_b2 = g_a2.sum(0)
            g_h1 = g_a2 @ W2.T
            g_val = g_h1 * sig_gate
            g_gate = g_h1 * val * sig_gate * (1 - sig_gate)
            g_W_val = z.T @ g_val + L2 * W_val
            g_b_val = g_val.sum(0)
            g_W_gate = z.T @ g_gate + L2 * W_gate
            g_b_gate = g_gate.sum(0)

            grads = [g_W_val, g_W_gate, g_b_val, g_b_gate, g_W2, g_b2, g_W3, g_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)

    # Build per-byte lookup tables for first layer
    off = 0
    T_val, T_gate = [], []
    for E in enc:
        kj = E.shape[1]
        T_val.append((E.astype(np.float32) @ W_val[off:off + kj]).astype(np.float32))
        T_gate.append((E.astype(np.float32) @ W_gate[off:off + kj]).astype(np.float32))
        off += kj

    # Pack weights
    magic = 0x474D4C31  # 'GML1'
    d = X.shape[1]
    header = struct.pack("<5i", magic, d, H1, H2, C)
    body = (
        np.stack(T_val).astype("<f4").tobytes() +
        np.stack(T_gate).astype("<f4").tobytes() +
        b_val.astype("<f4").tobytes() +
        b_gate.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-mlp-gated inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0/1).
 * Weights format (little-endian):
 *   int32 magic=0x474D4C31, d, H1, H2, C
 *   float32 T_val[d][256][H1], T_gate[d][256][H1]
 *   float32 b_val[H1], b_gate[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x474D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    long expected = 20L
        + 4L * d * 256 * H1 * 2   // T_val + T_gate
        + 4L * (H1 * 2 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *T_val = (const float *)(hd + 5);
    const float *T_gate = T_val + (long)d * 256 * H1;
    const float *b_val = T_gate + (long)d * 256 * H1;
    const float *b_gate = b_val + H1;
    const float *W2 = b_gate + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc_val = malloc(sizeof(float) * H1);
    float *acc_gate = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: accumulate per-byte lookups
        for (int h = 0; h < H1; h++) {
            acc_val[h] = b_val[h];
            acc_gate[h] = b_gate[h];
        }
        for (int j = 0; j < d; j++) {
            const float *tv = T_val + ((long)j * 256 + xi[j]) * H1;
            const float *tg = T_gate + ((long)j * 256 + xi[j]) * H1;
            for (int h = 0; h < H1; h++) {
                acc_val[h] += tv[h];
                acc_gate[h] += tg[h];
            }
        }
        // Gated activation
        for (int h = 0; h < H1; h++) {
            h1[h] = acc_val[h] * fast_sigmoid(acc_gate[h]);
        }

        // Second layer: ReLU
        for (int h = 0; h < H2; h++) {
            float sum = b2[h];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + h];
            h2[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int h = 0; h < H2; h++) sum += h2[h] * W3[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```