```hypothesis
Family: label-embngram (Embedding N-gram Mixture with Neural Gating).
Why: Learned character embeddings generalize across the 65-class alphabet; explicit n-gram suffixes (orders 1–4) capture local structure like Kneser-Ney; a tiny context-dependent gate (16×E → 32 ReLU → 4 softmax) replaces fixed backoff weights with adaptive interpolation. This should exceed label-kn's 0.5157 by sharing statistical strength across similar characters and contexts.
Failure signal: dev accuracy ≤ 0.51 or inference > 2× label-kn's instruction count.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 16          # embedding dim
H_GATE = 32     # gate hidden units
MAX_ORDER = 4   # n-gram orders 1..4
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x, dtype=np.float32)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    p = softmax(logits)
    p[np.arange(len(y)), y] -= 1.0
    return (p / len(y)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]  # 65
    d = card["input"]["bytes"]  # 16

    # Build vocabulary from all context bytes
    vocab = np.unique(X_bytes)
    V = len(vocab)
    byte_to_vocab = np.full(256, 255, dtype=np.uint8)
    byte_to_vocab[vocab] = np.arange(V, dtype=np.uint8)
    X = byte_to_vocab[X_bytes]  # (N, 16) indices 0..V-1

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: V x E
    emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / V)).astype(np.float32)
    # N-gram weights: for each order 1..MAX_ORDER, W_n (E, C), b_n (C)
    W_ng = []
    b_ng = []
    for _ in range(MAX_ORDER):
        W = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        b = np.zeros(C, np.float32)
        W_ng.append(W); b_ng.append(b)
    # Gate: W1 (16*E, H), b1 (H), W2 (H, MAX_ORDER), b2 (MAX_ORDER)
    gate_in_dim = 16 * E
    W1 = (rng.uniform(-1, 1, (gate_in_dim, H_GATE)) * math.sqrt(6.0 / gate_in_dim)).astype(np.float32)
    b1 = np.zeros(H_GATE, np.float32)
    W2 = (rng.uniform(-1, 1, (H_GATE, MAX_ORDER)) * math.sqrt(6.0 / H_GATE)).astype(np.float32)
    b2 = np.zeros(MAX_ORDER, np.float32)

    params = [emb] + W_ng + b_ng + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)

            # Embeddings for all positions: (B, 16, E)
            emb_x = emb[xb]      # (B, 16, E)

            # Gate input: concat embeddings (B, 16*E)
            gate_in = emb_x.reshape(len(idx), -1)

            # Gate forward
            h_gate = gate_in @ W1 + b1          # (B, H)
            h_gate_relu = np.maximum(h_gate, 0)
            gate_logits = h_gate_relu @ W2 + b2 # (B, MAX_ORDER)
            gate_weights = softmax(gate_logits) # (B, MAX_ORDER)

            # N-gram logits for each order
            logits_orders = []
            for o in range(MAX_ORDER):
                # Sum last (o+1) embeddings: positions 15-o .. 15
                sum_emb = emb_x[:, 15-o:, :].sum(axis=1)  # (B, E)
                logits_o = sum_emb @ W_ng[o] + b_ng[o]    # (B, C)
                logits_orders.append(logits_o)

            # Mixture
            logits = np.zeros((len(idx), C), np.float32)
            for o in range(MAX_ORDER):
                logits += gate_weights[:, o:o+1] * logits_orders[o]

            # Loss gradient
            g = cross_entropy_grad(logits, yb)  # (B, C)

            # Backprop
            # Gradient wrt logits_orders[o]
            grad_logits_o = [gate_weights[:, o:o+1] * g for o in range(MAX_ORDER)]

            # Gradient wrt gate_weights
            grad_gate_w = np.zeros((len(idx), MAX_ORDER), np.float32)
            for o in range(MAX_ORDER):
                grad_gate_w[:, o] = (g * logits_orders[o]).sum(axis=1)

            # Gradient wrt gate_logits (softmax)
            # dL/dz = p * (dL/dp - sum(p * dL/dp))
            # Here p = gate_weights, dL/dp = grad_gate_w
            sum_p_dLdp = (gate_weights * grad_gate_w).sum(axis=1, keepdims=True)
            grad_gate_logits = gate_weights * (grad_gate_w - sum_p_dLdp)  # (B, MAX_ORDER)

            # Gate backward
            grad_h_relu = grad_gate_logits @ W2.T  # (B, H)
            grad_h = grad_h_relu * (h_gate > 0)
            grad_W2 = h_gate_relu.T @ grad_gate_logits
            grad_b2 = grad_gate_logits.sum(axis=0)
            grad_W1 = gate_in.T @ grad_h
            grad_b1 = grad_h.sum(axis=0)
            grad_gate_in = grad_h @ W1.T  # (B, 16*E)

            # Gradient wrt emb_x from gate
            grad_emb_x_gate = grad_gate_in.reshape(len(idx), 16, E)

            # Gradient wrt emb_x and W_ng, b_ng from n-gram logits
            grad_emb_x_ng = np.zeros_like(emb_x)
            grad_W_ng = [np.zeros_like(W) for W in W_ng]
            grad_b_ng = [np.zeros_like(b) for b in b_ng]
            for o in range(MAX_ORDER):
                # sum_emb = emb_x[:, 15-o:, :].sum(axis=1)
                # logits_o = sum_emb @ W_ng[o] + b_ng[o]
                # dL/dsum_emb = grad_logits_o[o] @ W_ng[o].T
                grad_sum_emb = grad_logits_o[o] @ W_ng[o].T  # (B, E)
                # Distribute to last o+1 positions
                for pos in range(15-o, 16):
                    grad_emb_x_ng[:, pos, :] += grad_sum_emb
                grad_W_ng[o] = emb_x[:, 15-o:, :].sum(axis=1).T @ grad_logits_o[o]
                grad_b_ng[o] = grad_logits_o[o].sum(axis=0)

            grad_emb_x = grad_emb_x_gate + grad_emb_x_ng  # (B, 16, E)

            # Gradient wrt embedding table
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_emb_x.reshape(-1, E))

            # Add L2 regularization
            grad_emb += L2 * emb
            for o in range(MAX_ORDER):
                grad_W_ng[o] += L2 * W_ng[o]
                grad_W1 += L2 * W1
                grad_W2 += L2 * W2

            # Pack gradients in same order as params
            grads = [grad_emb] + grad_W_ng + grad_b_ng + [grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights for infer.c
    # Format:
    # magic (uint32), V, E, MAX_ORDER, H_GATE, C (int32 each) = 6 ints
    # byte_to_vocab: 256 uint8
    # emb: V * E float32
    # for each order: W_ng[o] (E*C float32), b_ng[o] (C float32)
    # gate: W1 (16*E * H float32), b1 (H float32), W2 (H * MAX_ORDER float32), b2 (MAX_ORDER float32)
    magic = 0x454E474D  # 'ENGM'
    header = struct.pack("<6i", magic, V, E, MAX_ORDER, H_GATE, C)
    out = header
    out += byte_to_vocab.tobytes()
    out += emb.astype("<f4").tobytes()
    for o in range(MAX_ORDER):
        out += W_ng[o].astype("<f4").tobytes()
        out += b_ng[o].astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embngram inference: ./infer weights.bin in.rec N */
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454E474D) { fprintf(stderr, "bad magic\n"); return 3; }
    int V = hd[1], E = hd[2], MAX_ORDER = hd[3], H_GATE = hd[4], C = hd[5];
    if (C != 65 || MAX_ORDER != 4 || V < 1 || V > 256 || E < 1 || H_GATE < 1) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }

    const unsigned char *byte_to_vocab = wb + 24;
    const float *emb = (const float *)(byte_to_vocab + 256);
    size_t emb_size = (size_t)V * E;
    const float *W_ng = emb + emb_size;
    const float *b_ng = W_ng + (size_t)MAX_ORDER * E * C;
    const float *W1 = b_ng + (size_t)MAX_ORDER * C;
    const float *b1 = W1 + (size_t)16 * E * H_GATE;
    const float *W2 = b1 + H_GATE;
    const float *b2 = W2 + (size_t)H_GATE * MAX_ORDER;

    size_t expected = 24 + 256 + 4 * (emb_size + (size_t)MAX_ORDER * (E * C + C) + 16 * E * H_GATE + H_GATE + H_GATE * MAX_ORDER + MAX_ORDER);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *gate_in = malloc(sizeof(float) * 16 * E);
    float *h_gate = malloc(sizeof(float) * H_GATE);
    float *gate_logits = malloc(sizeof(float) * MAX_ORDER);
    float *gate_w = malloc(sizeof(float) * MAX_ORDER);
    float *logits = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Embed 16 bytes
        for (int p = 0; p < 16; p++) {
            uint8_t v = byte_to_vocab[xi[p]];
            if (v >= V) { fprintf(stderr, "OOV byte %d at pos %d\n", xi[p], p); return 3; }
            const float *e = emb + (size_t)v * E;
            memcpy(gate_in + p * E, e, sizeof(float) * E);
        }

        // Gate: h = ReLU(gate_in @ W1 + b1)
        for (int h = 0; h < H_GATE; h++) {
            float s = b1[h];
            for (int j = 0; j < 16 * E; j++) s += gate_in[j] * W1[(size_t)j * H_GATE + h];
            h_gate[h] = s > 0.0f ? s : 0.0f;
        }
        // gate_logits = h_gate @ W2 + b2
        for (int o = 0; o < MAX_ORDER; o++) {
            float s = b2[o];
            for (int h = 0; h < H_GATE; h++) s += h_gate[h] * W2[(size_t)h * MAX_ORDER + o];
            gate_logits[o] = s;
        }
        // Softmax gate_logits
        float max_g = gate_logits[0];
        for (int o = 1; o < MAX_ORDER; o++) if (gate_logits[o] > max_g) max_g = gate_logits[o];
        float sum_g = 0;
        for (int o = 0; o < MAX_ORDER; o++) {
            gate_w[o] = expf(gate_logits[o] - max_g);
            sum_g += gate_w[o];
        }
        for (int o = 0; o < MAX_ORDER; o++) gate_w[o] /= sum_g;

        // Zero logits
        memset(logits, 0, sizeof(float) * C);

        // For each order
        for (int o = 0; o < MAX_ORDER; o++) {
            // Sum last (o+1) embeddings
            memset(sum_emb, 0, sizeof(float) * E);
            for (int p = 15 - o; p < 16; p++) {
                for (int e = 0; e < E; e++) sum_emb[e] += gate_in[p * E + e];
            }
            // logits += gate_w[o] * (sum_emb @ W_ng[o] + b_ng[o])
            const float *W_o = W_ng + (size_t)o * E * C;
            const float *b_o = b_ng + (size_t)o * C;
            for (int c = 0; c < C; c++) {
                float s = b_o[c];
                for (int e = 0; e < E; e++) s += sum_emb[e] * W_o[(size_t)e * C + c];
                logits[c] += gate_w[o] * s;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(gate_in); free(h_gate); free(gate_logits); free(gate_w); free(logits); free(sum_emb);
    return 0;
}
```