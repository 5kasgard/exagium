```hypothesis
Family: label-embmlp (positional embeddings + one hidden ReLU layer). 
Why: Character-level language modeling benefits from learned positional embeddings that capture position-specific character statistics, and a hidden layer allows modeling interactions between positions. This should beat Kneser-Ney (0.5157) by generalizing better than fixed n-grams while staying fast via precomputed lookup tables. 
Failure sign: Dev accuracy ≤ 0.51 or inference cost > 2× label-linear.
```

```python
"""label-embmlp: positional embeddings + one ReLU layer for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x454D424D, d, E, H, C; uint8 map[256]; float32 T[d][66][W]; float32 b1[W];
if H>0: float32 W2[H][C], float32 b2[C] (W=H if H>0 else C)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding size per position
H = 128         # hidden size (0 for linear)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x454D424D  # 'EMBM'
UNK_IDX = 65        # index for unseen bytes (0..64 are the 65 classes)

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
    class_chars = card["class_chars"]   # list of 65 single-character strings

    # Build byte->class index map (0..64), default UNK_IDX (65)
    byte_to_class = np.full(256, UNK_IDX, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert input bytes to class indices (0..65)
    X_idx = byte_to_class[X_bytes]      # shape (n, d), values 0..65

    rng = np.random.default_rng(SEED)

    # Parameters
    # embeddings: (d, 66, E)
    embeddings = rng.normal(0, 0.01, (d, 66, E)).astype(np.float32)
    if H:
        W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [embeddings, W1, b1, W2, b2]
    else:
        W_out = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, C)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [embeddings, W_out, b_out]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute positional offsets for embedding lookup
    pos_idx = np.arange(d, dtype=np.int32)  # (d,)

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_idx = X_idx[idx]      # (B, d)
            yy = y[idx]             # (B,)

            # Embedding lookup: (B, d, E)
            emb = embeddings[pos_idx[None, :], x_idx]   # advanced indexing
            z = emb.reshape(len(idx), -1)               # (B, d*E)

            # Forward
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = z @ W_out + b_out

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            # Backward
            if H:
                grad_h = grad_logits @ W2.T
                grad_a = grad_h * (a > 0)
                grad_W2 = h.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(0)
                grad_W1 = z.T @ grad_a + L2 * W1
                grad_b1 = grad_a.sum(0)
                grad_z = grad_a @ W1.T
                # Gradient wrt embeddings: scatter-add from grad_z (B, d*E) to (d, 66, E)
                grad_emb = np.zeros_like(embeddings)
                grad_z_reshaped = grad_z.reshape(len(idx), d, E)
                # Use np.add.at for scatter-add
                np.add.at(grad_emb, (pos_idx[None, :], x_idx), grad_z_reshaped)
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W_out = z.T @ grad_logits + L2 * W_out
                grad_b_out = grad_logits.sum(0)
                grad_z = grad_logits @ W_out.T
                grad_emb = np.zeros_like(embeddings)
                grad_z_reshaped = grad_z.reshape(len(idx), d, E)
                np.add.at(grad_emb, (pos_idx[None, :], x_idx), grad_z_reshaped)
                grads = [grad_emb, grad_W_out, grad_b_out]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- Export weights ---
    # Precompute lookup tables T: for each position j (0..d-1) and class index c (0..65),
    # the contribution to the first layer (size W = H if H else C)
    W = H if H else C
    T = np.zeros((d, 66, W), dtype=np.float32)
    for j in range(d):
        for c in range(66):
            vec = embeddings[j, c]  # (E,)
            if H:
                # Contribution to hidden layer: vec @ W1_block[j]
                T[j, c] = vec @ W1[j*E:(j+1)*E]
            else:
                # Contribution to output layer: vec @ W_out_block[j]
                T[j, c] = vec @ W_out[j*E:(j+1)*E]

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        # Header: magic, d, E, H, C (5 int32)
        f.write(struct.pack("<5i", MAGIC, d, E, H, C))
        # Mapping table: 256 uint8
        f.write(byte_to_class.tobytes())
        # T table: float32 [d][66][W] in row-major order (d, 66, W)
        f.write(T.astype("<f4").tobytes())
        # First layer bias
        if H:
            f.write(b1.astype("<f4").tobytes())
            f.write(W2.astype("<f4").tobytes())
            f.write(b2.astype("<f4").tobytes())
        else:
            f.write(b_out.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte class index (0..64).
 * Weights format: see train.py. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    int W = H ? H : C;

    // Mapping table: 256 uint8 after header (20 bytes)
    const unsigned char *map = wb + 20;
    // T table: float32 [d][66][W]
    const float *T = (const float *)(map + 256);
    // Biases and possibly W2, b2
    const float *b1 = T + (long)d * 66 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    // Validate file size
    long expected = 20 + 256 + 4L * ((long)d * 66 * W + W + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Zero accumulators
        for (int w = 0; w < W; w++) acc[w] = b1[w];

        // Sum lookup tables
        for (int j = 0; j < d; j++) {
            unsigned char cls = map[xi[j]];  // 0..65
            const float *t = T + ((long)j * 66 + cls) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        const float *logits = acc;
        if (H) {
            // ReLU then output layer
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                const float *w2u = W2 + (long)u * C;
                for (int c = 0; c < C; c++) sc[c] += h * w2u[c];
            }
            logits = sc;
        }

        best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```