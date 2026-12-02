```hypothesis
Family: label-embedmlp (embedding + one-hidden-layer MLP on 16-char context).
Why: Character embeddings capture semantic similarity; a tanh hidden layer models non-linear interactions across the full 16-byte window, outperforming fixed-order n-grams. Moderate parameter count (~80k) fits 24k training examples.
Failure: Dev accuracy ≤ 0.5157 (label-kn) or inference cost (instructions/item) exceeds label-linear by >10×.
```

```python
"""label-embedmlp: embedding + one-hidden-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
E = 32          # embedding dimension
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    L = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # Build byte->index mapping (0..64), 255 for unknown
    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # Map to class indices
    X = byte_to_idx[X_bytes].astype(np.int32)   # (N, L)
    y = byte_to_idx[y_bytes].astype(np.int64)   # (N,)
    N = X.shape[0]

    # Sanity: no unknown bytes
    assert np.all(X != 255) and np.all(y != 255)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: (C, E)
    emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / C)).astype(np.float32)
    # Hidden layer: input = L*E, output = H
    W1 = (rng.uniform(-1, 1, (L * E, H)) * math.sqrt(6.0 / (L * E))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # Output layer: input = H, output = C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state: (m, v) for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, L)
            y_batch = y[idx]          # (B,)
            B = x_batch.shape[0]

            # Forward
            # Embedding lookup: (B, L, E)
            x_emb = emb[x_batch]      # (B, L, E)
            x_flat = x_emb.reshape(B, L * E)  # (B, L*E)
            h_pre = x_flat @ W1 + b1  # (B, H)
            h = np.tanh(h_pre)        # (B, H)
            logits = h @ W2 + b2      # (B, C)

            # Softmax cross-entropy loss gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)  # (B, C)
            probs[np.arange(B), y_batch] -= 1.0
            probs /= B  # gradient of loss w.r.t logits

            # Backprop
            grad_W2 = h.T @ probs + L2 * W2          # (H, C)
            grad_b2 = probs.sum(axis=0)              # (C,)
            grad_h = probs @ W2.T                    # (B, H)
            grad_h_pre = grad_h * (1 - h * h)        # (B, H)  derivative of tanh
            grad_W1 = x_flat.T @ grad_h_pre + L2 * W1 # (L*E, H)
            grad_b1 = grad_h_pre.sum(axis=0)          # (H,)
            grad_x_flat = grad_h_pre @ W1.T           # (B, L*E)
            grad_x_emb = grad_x_flat.reshape(B, L, E) # (B, L, E)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, x_batch.reshape(-1), grad_x_emb.reshape(-1, E))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights file
    # Magic: 0x454D4244 ("EMBD" little-endian)
    # L, E, H, C as int32
    # byte_to_idx: 256 uint8
    # Embeddings: C*E float32
    # W1: (L*E)*H float32
    # b1: H float32
    # W2: H*C float32
    # b2: C float32
    magic = 0x454D4244
    header = struct.pack("<5i", magic, L, E, H, C)
    mapping_bytes = byte_to_idx.tobytes()
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + mapping_bytes + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (length-prefixed). Output record: 1 byte class index. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (L != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 + 256 + (size_t)C * E + (size_t)L * E * H + H + (size_t)H * C + C;
    expected *= sizeof(float);
    expected += 20 + 256; // header + mapping
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *byte_to_idx = wb + 20;
    float *p = (float *)(wb + 20 + 256);
    float *emb = p; p += (size_t)C * E;
    float *W1 = p; p += (size_t)L * E * H;
    float *b1 = p; p += H;
    float *W2 = p; p += (size_t)H * C;
    float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc((size_t)L * E * sizeof(float));
    float *h = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < L; j++) {
            int idx = byte_to_idx[xi[j]];
            if (idx == 255) idx = 0; // fallback, should not happen
            const float *e = emb + (size_t)idx * E;
            memcpy(x_emb + (size_t)j * E, e, E * sizeof(float));
        }

        // Hidden layer: h = tanh(x_emb * W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < L * E; v++) sum += x_emb[v] * W1[(size_t)v * H + u];
            h[u] = tanhf(sum);
        }

        // Output layer: logits = h * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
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