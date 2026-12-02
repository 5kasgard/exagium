```hypothesis
A small recurrent neural network (RNN) with shared character embeddings can model sequential dependencies in the 16-byte context more effectively than n-grams or fixed-window MLPs. The RNN processes the context step-by-step, maintaining a hidden state that captures longer-range patterns, and its parameter count stays modest (embedding + recurrent + output layers). If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline), the hypothesis that a simple RNN suffices is falsified.
```

```python
"""label-rnn: character-level RNN for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: shared embedding (65 chars -> E), tanh RNN (E->H, H->H), linear output (H->65).
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train.
Exported weights: magic, E, H, C, d; uint8 map[256]; float32 embed[65][E], Wxh[E][H], Whh[H][H], bh[H], Why[H][C], by[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
E = 32        # embedding dimension
H = 64        # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
CLIP = 1.0    # gradient clipping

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
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # Build byte->index map (0..64) for the 65 characters; others -> 0 (should not occur)
    byte_to_idx = np.full(256, 0, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X_bytes.shape[0]

    # Convert to indices
    X = byte_to_idx[X_bytes]            # (n, d) int64
    y = byte_to_idx[y_bytes]            # (n,) int64

    # Shuffle once for deterministic minibatches
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n)
    X, y = X[order], y[order]

    # Initialize parameters
    # embedding: (65, E)
    embed = (rng.uniform(-1, 1, (65, E)) * math.sqrt(6.0 / (65 + E))).astype(np.float32)
    # Wxh: (E, H), Whh: (H, H), bh: (H,)
    Wxh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    Whh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    bh = np.zeros(H, np.float32)
    # Why: (H, C), by: (C,)
    Why = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    by = np.zeros(C, np.float32)

    params = [embed, Wxh, Whh, bh, Why, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-allocate arrays for forward/backward to reduce allocations
    # We'll process one minibatch at a time
    for epoch in range(EPOCHS):
        # Shuffle each epoch
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward pass
            h = np.zeros((b, H), np.float32)   # hidden state
            # Store hidden states for BPTT: (d+1, b, H)  (h_0 = 0)
            hs = np.zeros((d + 1, b, H), np.float32)
            # Store pre-activations for tanh derivative
            pre = np.zeros((d, b, H), np.float32)
            # Embeddings for each step: (d, b, E)
            embs = embed[xb.T]                 # (d, b, E)

            for step in range(d):
                # h_t = tanh(emb_t @ Wxh + h_{t-1} @ Whh + bh)
                pre[step] = embs[step] @ Wxh + h @ Whh + bh
                h = np.tanh(pre[step])
                hs[step + 1] = h

            # Output logits
            logits = h @ Why + by              # (b, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs
            grad_logits[np.arange(b), yb] -= 1.0
            grad_logits /= b

            # Backward pass
            # Output layer gradients
            grad_Why = h.T @ grad_logits
            grad_by = grad_logits.sum(axis=0)

            grad_h = grad_logits @ Why.T       # (b, H)

            # Initialize parameter gradients
            g_embed = np.zeros_like(embed)
            g_Wxh = np.zeros_like(Wxh)
            g_Whh = np.zeros_like(Whh)
            g_bh = np.zeros_like(bh)

            # BPTT
            for step in reversed(range(d)):
                # tanh derivative
                grad_pre = grad_h * (1.0 - hs[step + 1] ** 2)   # (b, H)
                # Accumulate gradients for recurrent weights
                g_Wxh += embs[step].T @ grad_pre
                g_Whh += hs[step].T @ grad_pre
                g_bh += grad_pre.sum(axis=0)
                # Embedding gradients
                # embs[step] is (b, E), we need to scatter-add to g_embed
                np.add.at(g_embed, xb[:, step], grad_pre @ Wxh.T)
                # Propagate to previous hidden state
                grad_h = grad_pre @ Whh.T

            # Add L2 regularization gradients
            g_embed += L2 * embed
            g_Wxh += L2 * Wxh
            g_Whh += L2 * Whh
            g_bh += L2 * bh
            grad_Why += L2 * Why
            grad_by += L2 * by

            # Gradient clipping (global norm)
            all_grads = [g_embed, g_Wxh, g_Whh, g_bh, grad_Why, grad_by]
            total_norm = math.sqrt(sum(np.sum(g * g) for g in all_grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in all_grads:
                    g *= scale

            # Adam update
            t += 1
            grads = [g_embed, g_Wxh, g_Whh, g_bh, grad_Why, grad_by]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights for inference
    # Header: magic, E, H, C, d
    header = struct.pack("<5i", 0x524E4E, E, H, C, d)
    # Mapping table: 256 bytes
    map_bytes = byte_to_idx.tobytes()
    # Float32 arrays in order: embed, Wxh, Whh, bh, Why, by
    float_arrays = [embed, Wxh, Whh, bh, Why, by]
    float_bytes = b"".join(arr.astype("<f4").tobytes() for arr in float_arrays)

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(map_bytes)
        f.write(float_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic (0x524E4E), int32 E, int32 H, int32 C, int32 d
 *   uint8 map[256]  // byte -> class index (0..64)
 *   float32 embed[65][E], Wxh[E][H], Whh[H][H], bh[H], Why[H][C], by[C] */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 + 256) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    if (hd[0] != 0x524E4E) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C != 65 || d != 16 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    const unsigned char *map = w + 20;
    const float *fp = (const float *)(w + 20 + 256);
    size_t expect_floats = (size_t)65 * E + (size_t)E * H + (size_t)H * H + H + (size_t)H * C + C;
    if (nw != 20 + 256 + (long)expect_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = fp; fp += 65 * E;
    const float *Wxh = fp; fp += E * H;
    const float *Whh = fp; fp += H * H;
    const float *bh = fp; fp += H;
    const float *Why = fp; fp += H * C;
    const float *by = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));
    unsigned char out[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            int idx = map[xi[step]];
            // h = tanh(embed[idx] @ Wxh + h @ Whh + bh)
            // tmp = embed[idx] @ Wxh
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                const float *e = embed + idx * E;
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wxh[k2 * H + j];
                tmp[j] = sum;
            }
            // add h @ Whh
            for (int j = 0; j < H; j++) {
                float sum = tmp[j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[k2 * H + j];
                h[j] = tanhf(sum);
            }
        }
        // logits = h @ Why + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out[0] = best;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```