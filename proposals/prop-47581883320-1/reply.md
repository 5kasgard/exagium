```hypothesis
Family: label-embed-mlp (per-position embeddings + 2-layer ReLU MLP).
Why: The 16-byte context has strong positional and sequential structure. Per-position embeddings (65 vocab, dim 32) compress the one-hot tables of label-linear, sharing statistical strength across positions while retaining position sensitivity. Two hidden layers (256, 128) with dropout and L2 capture non-linear interactions missed by linear models and n-grams. On tiny Shakespeare, this architecture should exceed the 5-gram Kneser-Ney ceiling (0.5157) by modeling longer-range dependencies (16 chars) with far fewer parameters than a full n-gram table.
Failure signal: If dev accuracy ≤ 0.5157 or inference cost ≥ 2× label-linear, the family does not meet the goal.
```

```python
"""label-embed-mlp: per-position embeddings + 2-hidden-layer ReLU MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic=0x454D4244 ('EMBD')
  int32  d=16, V=65, E=32, H1=256, H2=128, C=65
  float32 emb[d][V][E]            (16*65*32)
  float32 W1[d*E, H1], b1[H1]     (512*256 + 256)
  float32 W2[H1, H2], b2[H2]      (256*128 + 128)
  float32 W3[H2, C],  b3[C]       (128*65  + 65)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
E, H1, H2 = 32, 256, 128
LR, L2, DROPOUT = 1e-3, 1e-5, 0.1
BATCH, SAMPLES, MAX_EPOCHS = 64, 600000, 100

# Fixed class_chars from the card (order = class index)
CLASS_CHARS = [
    "\n", " ", "!", "$", "&", "'", ",", "-", ".", "3", ":", ";", "?",
    "A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    "a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z"
]
BYTE_TO_CLASS = np.zeros(256, dtype=np.int32)
for idx, ch in enumerate(CLASS_CHARS):
    BYTE_TO_CLASS[ord(ch)] = idx


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Map raw bytes to class indices 0..64
    X = BYTE_TO_CLASS[X_bytes]   # (n, 16) int32
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1, (d, 65, E)) * math.sqrt(1.0 / 65)).astype(np.float32)
    W1 = (rng.normal(0, 1, (d * E, H1)) * math.sqrt(2.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, 1, (H1, H2)) * math.sqrt(2.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, 1, (H2, C)) * math.sqrt(2.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)

            # Forward
            # Embedding lookup: (B, 16, E)
            e = emb[np.arange(d)[None, :, None], xb[:, :, None], np.arange(E)[None, None, :]]  # (B,16,E)
            flat = e.reshape(BATCH, d * E)  # (B, 512)

            h1 = flat @ W1 + b1
            h1 = np.maximum(h1, 0)
            # Dropout on h1
            mask1 = (rng.random(h1.shape) > DROPOUT).astype(np.float32)
            h1 *= mask1 / (1.0 - DROPOUT)

            h2 = h1 @ W2 + b2
            h2 = np.maximum(h2, 0)
            mask2 = (rng.random(h2.shape) > DROPOUT).astype(np.float32)
            h2 *= mask2 / (1.0 - DROPOUT)

            logits = h2 @ W3 + b3  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)  # (B, C)

            # Backprop
            g_W3 = h2.T @ probs
            g_b3 = probs.sum(axis=0)

            g_h2 = probs @ W3.T
            g_h2 *= (h2 > 0)
            g_h2 *= mask2 / (1.0 - DROPOUT)

            g_W2 = h1.T @ g_h2
            g_b2 = g_h2.sum(axis=0)

            g_h1 = g_h2 @ W2.T
            g_h1 *= (h1 > 0)
            g_h1 *= mask1 / (1.0 - DROPOUT)

            g_W1 = flat.T @ g_h1
            g_b1 = g_h1.sum(axis=0)

            g_flat = g_h1 @ W1.T  # (B, d*E)
            g_e = g_flat.reshape(BATCH, d, E)  # (B,16,E)

            # Embedding gradient: scatter-add
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, (np.arange(d)[:, None], xb.T, np.arange(E)[None, :]), g_e.transpose(1, 0, 2))

            # L2 regularization
            g_W1 += L2 * W1; g_W2 += L2 * W2; g_W3 += L2 * W3
            g_emb += L2 * emb

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<7i", magic, d, 65, E, H1, H2, C)
    blob = (emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)


if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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

/* Mapping from raw byte (0..255) to class index (0..64) — matches train.py */
static const unsigned char BYTE_TO_CLASS[256] = {
    ['\n'] = 0, [' '] = 1, ['!'] = 2, ['$'] = 3, ['&'] = 4, ['\''] = 5, [','] = 6, ['-'] = 7,
    ['.'] = 8, ['3'] = 9, [':'] = 10, [';'] = 11, ['?'] = 12,
    ['A'] = 13, ['B'] = 14, ['C'] = 15, ['D'] = 16, ['E'] = 17, ['F'] = 18, ['G'] = 19, ['H'] = 20,
    ['I'] = 21, ['J'] = 22, ['K'] = 23, ['L'] = 24, ['M'] = 25, ['N'] = 26, ['O'] = 27, ['P'] = 28,
    ['Q'] = 29, ['R'] = 30, ['S'] = 31, ['T'] = 32, ['U'] = 33, ['V'] = 34, ['W'] = 35, ['X'] = 36,
    ['Y'] = 37, ['Z'] = 38,
    ['a'] = 39, ['b'] = 40, ['c'] = 41, ['d'] = 42, ['e'] = 43, ['f'] = 44, ['g'] = 45, ['h'] = 46,
    ['i'] = 47, ['j'] = 48, ['k'] = 49, ['l'] = 50, ['m'] = 51, ['n'] = 52, ['o'] = 53, ['p'] = 54,
    ['q'] = 55, ['r'] = 56, ['s'] = 57, ['t'] = 58, ['u'] = 59, ['v'] = 60, ['w'] = 61, ['x'] = 62,
    ['y'] = 63, ['z'] = 64
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], V = (int)hd[2], E = (int)hd[3], H1 = (int)hd[4], H2 = (int)hd[5], C = (int)hd[6];
    if (d != 16 || V != 65 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 28 +
        (size_t)d * V * E * 4 +
        ((size_t)d * E * H1 + H1) * 4 +
        ((size_t)H1 * H2 + H2) * 4 +
        ((size_t)H2 * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *emb = p; p += d * V * E;
    const float *W1 = p; p += d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);
    float *flat = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup + concat */
        for (int j = 0; j < d; j++) {
            unsigned char cls = BYTE_TO_CLASS[xi[j]];
            const float *e = emb + ((j * V + cls) * E);
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        /* Layer 1: flat (d*E) -> h1 (H1) ReLU */
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += flat[v] * W1[v * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }

        /* Layer 2: h1 (H1) -> h2 (H2) ReLU */
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[v * H2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }

        /* Output: h2 (H2) -> logits (C) */
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[u * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h1); free(h2); free(logits); free(flat);
    return 0;
}
```