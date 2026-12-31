```hypothesis
Family: label-embmlp — position-specific embeddings + two ReLU layers.
Why: Kneser-Ney smooths n-gram counts; a neural net with learned embeddings captures analogies and longer-range patterns in the 16-byte context. Two hidden layers (256, 128) give enough capacity to model the 65-class distribution.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference > 50k Ir/item.
```

```python
"""label-embmlp: position-specific embeddings + two ReLU layers for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy+stdlib only."""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 1
EMBED_DIM = 32
H1 = 256
H2 = 128
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
MAGIC = 0x454D424D  # 'EMBM'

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: (d, 256, E)
    scale_emb = math.sqrt(1.0 / EMBED_DIM)
    emb = (rng.normal(0, scale_emb, (d, 256, EMBED_DIM))).astype(np.float32)

    # Layer 1: (d*E) -> H1
    in_dim = d * EMBED_DIM
    scale1 = math.sqrt(6.0 / (in_dim + H1))
    W1 = (rng.uniform(-scale1, scale1, (in_dim, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)

    # Layer 2: H1 -> H2
    scale2 = math.sqrt(6.0 / (H1 + H2))
    W2 = (rng.uniform(-scale2, scale2, (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)

    # Output: H2 -> C
    scale_out = math.sqrt(6.0 / (H2 + C))
    Wout = (rng.uniform(-scale_out, scale_out, (H2, C))).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, Wout, bout]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            emb_seq = emb[np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, E)
            x = emb_seq.reshape(B, -1)                            # (B, d*E)

            h1 = x @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ Wout + bout

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_out = probs / B   # (B, C)

            # Backprop
            grad_Wout = h2_relu.T @ grad_out + L2 * Wout
            grad_bout = grad_out.sum(axis=0)

            grad_h2_relu = grad_out @ Wout.T
            grad_h2 = grad_h2_relu * (h2 > 0)
            grad_W2 = h1_relu.T @ grad_h2 + L2 * W2
            grad_b2 = grad_h2.sum(axis=0)

            grad_h1_relu = grad_h2 @ W2.T
            grad_h1 = grad_h1_relu * (h1 > 0)
            grad_W1 = x.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(axis=0)

            # Gradient w.r.t. embeddings: (B, d, E)
            grad_x = grad_h1 @ W1.T                     # (B, d*E)
            grad_emb_seq = grad_x.reshape(B, d, EMBED_DIM)  # (B, d, E)
            grad_emb = np.zeros_like(emb)
            # Accumulate over batch and positions
            for j in range(d):
                # grad_emb_seq[:, j, :] shape (B, E)
                # xb[:, j] shape (B,) indices 0..255
                np.add.at(grad_emb[j], xb[:, j], grad_emb_seq[:, j, :])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_Wout, grad_bout]

            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, E, H1, H2, C
    header = struct.pack("<6i", MAGIC, d, EMBED_DIM, H1, H2, C)
    # Flatten all arrays in order
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index (argmax). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected floats count
    long expected_floats = (long)d * 256 * E
                         + (long)d * E * H1 + H1
                         + (long)H1 * H2 + H2
                         + (long)H2 * C + C;
    if (nw != 24 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float *)(wb + 24);
    float *emb = p; p += (long)d * 256 * E;
    float *W1 = p; p += (long)d * E * H1;
    float *b1 = p; p += H1;
    float *W2 = p; p += (long)H1 * H2;
    float *b2 = p; p += H2;
    float *Wout = p; p += (long)H2 * C;
    float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Buffers for forward pass
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }

        // Layer 1: (d*E) -> H1, ReLU
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += emb_concat[v] * W1[(long)v * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: H1 -> H2, ReLU
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v * H2 + u];
            h2[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output: H2 -> C
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * Wout[(long)v * C + c];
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