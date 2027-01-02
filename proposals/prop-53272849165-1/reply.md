```hypothesis
Family: wide-deep-emb (wide & deep with per-feature embeddings).
Why: Adult has mixed ordinal/categorical features; embeddings capture non-linearities per feature, wide part memorizes frequent patterns, deep part generalizes. Beats GBDT by learning feature interactions directly. Failure: if dev accuracy ≤ 0.8664 or instructions/item ≥ 7570.
```

```python
"""Wide & Deep with per-feature embeddings for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: each of d=14 byte features -> embedding (256, E=8); concatenated (112-d).
Wide: linear on concatenated embeddings (112 -> C=2).
Deep: one hidden ReLU layer (112 -> H=32 -> 2).
Output = wide + deep. Trained with Adam (lr=3e-3, L2=1e-4), minibatch 64, epochs min(100, ceil(600000/n)).
Weights: magic 0x57444531, d, E, H, C; then embeddings[d][256][E], wide_W[112][C], wide_b[C],
         deep_W1[112][H], deep_b1[H], deep_W2[H][C], deep_b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dimension per feature
H = 32         # deep hidden units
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

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 14 and C == 2

    rng = np.random.default_rng(SEED)

    # Embeddings: one per feature, shape (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    # Wide: linear on concatenated embeddings (d*E -> C)
    wide_W = np.zeros((d * E, C), np.float32)
    wide_b = np.zeros(C, np.float32)

    # Deep: MLP (d*E -> H -> C)
    deep_W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    deep_b1 = np.zeros(H, np.float32)
    deep_W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    deep_b2 = np.zeros(C, np.float32)

    params = [emb, wide_W, wide_b, deep_W1, deep_b1, deep_W2, deep_b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Embedding lookup and concatenation
            emb_concat = np.concatenate([emb[j][xb[:, j]] for j in range(d)], axis=1)  # (B, d*E)

            # Forward
            wide_logits = emb_concat @ wide_W + wide_b
            hidden = np.maximum(emb_concat @ deep_W1 + deep_b1, 0)
            deep_logits = hidden @ deep_W2 + deep_b2
            logits = wide_logits + deep_logits

            # Gradient
            g = softmax_grad(logits, yb)  # (B, C)

            # Wide grads
            g_wide_W = emb_concat.T @ g + L2 * wide_W
            g_wide_b = g.sum(axis=0)

            # Deep grads
            g_deep_W2 = hidden.T @ g + L2 * deep_W2
            g_deep_b2 = g.sum(axis=0)
            gh = g @ deep_W2.T * (hidden > 0)
            g_deep_W1 = emb_concat.T @ gh + L2 * deep_W1
            g_deep_b1 = gh.sum(axis=0)

            # Embedding grads: split gh_back = (g @ wide_W.T) + (gh @ deep_W1.T)
            g_emb_concat = g @ wide_W.T + gh @ deep_W1.T  # (B, d*E)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                # scatter-add for each feature
                np.add.at(g_emb[j], xb[:, j], g_emb_concat[:, j * E:(j + 1) * E])
            g_emb += L2 * emb

            grads = [g_emb, g_wide_W, g_wide_b, g_deep_W1, g_deep_b1, g_deep_W2, g_deep_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", 0x57444531, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += wide_W.astype("<f4").tobytes()
    out += wide_b.astype("<f4").tobytes()
    out += deep_W1.astype("<f4").tobytes()
    out += deep_b1.astype("<f4").tobytes()
    out += deep_W2.astype("<f4").tobytes()
    out += deep_b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Wide & Deep with per-feature embeddings for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x57444531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 14 || E != 8 || H != 32 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * C + C +
                                (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)d * 256 * E;
    const float *wide_W = p; p += (long)d * E * C;
    const float *wide_b = p; p += C;
    const float *deep_W1 = p; p += (long)d * E * H;
    const float *deep_b1 = p; p += H;
    const float *deep_W2 = p; p += (long)H * C;
    const float *deep_b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        // Wide part
        for (int c = 0; c < C; c++) logits[c] = wide_b[c];
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int k = 0; k < d * E; k++) sum += concat[k] * wide_W[(long)k * C + c];
            logits[c] += sum;
        }

        // Deep part: hidden = ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = deep_b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * deep_W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output deep logits
        for (int c = 0; c < C; c++) {
            float sum = deep_b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * deep_W2[(long)h * C + c];
            logits[c] += sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```