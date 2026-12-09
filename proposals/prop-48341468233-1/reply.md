```hypothesis
Family: label-embmlp (positional character embeddings + 1-hidden-layer ReLU MLP).
Why: Kneser-Ney (label-kn) excels at counting n-grams but cannot generalize across similar contexts. Learned embeddings map each byte at each position to a dense vector, allowing the MLP to capture distributional similarities (e.g., vowels/consonants) and longer-range interactions beyond fixed Markov order. With 24k training items, a modest embedding size (E=32) and hidden layer (H=128) yields ~820K parameters, trainable in minutes.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn), the data is too small for neural generalization to beat smoothed counts, or the fixed 16-byte context lacks compositional structure exploitable by embeddings.
```

```python
"""label-embmlp: Positional byte embeddings + 1-hidden-layer ReLU MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Weights format: magic 0x454D424D, int32 d,E,H,C; float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori, no tuning split search)
E = 32          # embedding dimension per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    emb = rng.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)          # [d, 256, E]
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for y? Use indexing in loss.
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # [B, d]
            yb = y[idx]           # [B]
            B = len(yb)

            # ---- Forward ----
            # Gather embeddings: [B, d, E]
            x_emb = emb[:, xb.T, :].transpose(1, 0, 2)   # [B, d, E]
            x_flat = x_emb.reshape(B, d * E)             # [B, d*E]

            h_pre = x_flat @ W1 + b1                     # [B, H]
            h = np.maximum(h_pre, 0)                     # ReLU
            logits = h @ W2 + b2                         # [B, C]

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)     # [B, C]

            # ---- Backward ----
            # Output layer
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)

            dh = dlogits @ W2.T                          # [B, H]
            dh[h_pre <= 0] = 0.0                         # ReLU grad

            # Hidden layer
            dW1 = x_flat.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)

            dx_flat = dh @ W1.T                          # [B, d*E]
            dx_emb = dx_flat.reshape(B, d, E)            # [B, d, E]

            # Embedding gradients: scatter-add
            demb = np.zeros_like(emb)
            for j in range(d):
                bytes_j = xb[:, j]                       # [B]
                np.add.at(demb[j], bytes_j, dx_emb[:, j, :])

            grads = [demb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Write weights.bin ----
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, E, H, C)
    blob = header
    blob += emb.astype("<f4").tobytes()
    blob += W1.astype("<f4").tobytes()
    blob += b1.astype("<f4").tobytes()
    blob += W2.astype("<f4").tobytes()
    blob += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   uint32_t magic=0x454D424D, d, E, H, C
 *   float emb[d][256][E]
 *   float W1[d*E][H], b1[H]
 *   float W2[H][C], b2[C] */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * E * 4
        + (size_t)d * E * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (size_t)d * 256 * E;
    const float *b1 = W1 + (size_t)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // hidden = b1
        memcpy(hidden, b1, H * sizeof(float));

        // Accumulate embeddings * W1
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            const float *e = emb + ((size_t)j * 256 + byte) * E;   // [E]
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int ee = 0; ee < E; ee++) {
                    sum += e[ee] * W1[((size_t)j * E + ee) * H + h];
                }
                hidden[h] += sum;
            }
        }

        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // Output layer: scores = hidden @ W2 + b2
        memcpy(scores, b2, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w2h = W2 + (size_t)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w2h[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(scores);
    return 0;
}
```