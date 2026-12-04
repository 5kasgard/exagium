```hypothesis
A position-aware embedding MLP with two hidden layers (EmbMLP2) should capture local character dependencies better than a linear model or a single hidden layer. By learning a distinct 16-dimensional embedding for each of the 16 context positions (16×256×16 parameters) and processing the concatenated embeddings through two ReLU layers (256→128→64→65), the model gains expressive power while staying tiny (~111k parameters). It should surpass the Kneser-Ney baseline (0.5157) because neural embeddings generalize across similar contexts, whereas n-grams suffer from data sparsity. If dev accuracy stays ≤0.5157, the hypothesis fails.
```
```python
"""EmbMLP2: position-specific byte embeddings + two ReLU layers for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x454D4232, d=16, E=16, H1=128, H2=64, C=65
  float32 emb[d][256][E]       (16*256*16 = 65536)
  float32 W1[d*E][H1], b1[H1]  (256*128 + 128)
  float32 W2[H1][H2], b2[H2]   (128*64 + 64)
  float32 W3[H2][C],  b3[C]    (64*65 + 65)
Total ~ 111k floats ≈ 444 KiB.
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split, then trained on all train)
E, H1, H2 = 16, 128, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, targets):
    """Return gradient of cross-entropy w.r.t. logits, shape (batch, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H1)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            batch_size = xb.shape[0]

            # Forward
            # Embedding lookup: (d, batch, E) -> (batch, d*E)
            emb_x = emb[np.arange(d)[:, None], xb.T].transpose(1, 0, 2).reshape(batch_size, -1)
            h1 = emb_x @ W1 + b1
            h1r = np.maximum(h1, 0)
            h2 = h1r @ W2 + b2
            h2r = np.maximum(h2, 0)
            logits = h2r @ W3 + b3

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (batch, C)

            # Backward
            g_W3 = h2r.T @ g_logits + L2 * W3
            g_b3 = g_logits.sum(axis=0)
            g_h2r = g_logits @ W3.T
            g_h2 = g_h2r * (h2 > 0)
            g_W2 = h1r.T @ g_h2 + L2 * W2
            g_b2 = g_h2.sum(axis=0)
            g_h1r = g_h2 @ W2.T
            g_h1 = g_h1r * (h1 > 0)
            g_W1 = emb_x.T @ g_h1 + L2 * W1
            g_b1 = g_h1.sum(axis=0)
            # Embedding gradient: scatter-add
            g_emb = np.zeros_like(emb)
            g_emb_x = g_h1 @ W1.T  # (batch, d*E)
            g_emb_x = g_emb_x.reshape(batch_size, d, E)
            # g_emb_x[b, p, :] accumulates to g_emb[p, xb[b, p], :]
            for p in range(d):
                np.add.at(g_emb[p], xb[:, p], g_emb_x[:, p, :])
            g_emb += L2 * emb

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<6i", 0x454D4232, d, E, H1, H2, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* EmbMLP2 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 24 || hd[0] != 0x454D4232) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || E != 16 || H1 != 128 || H2 != 64 || C != 65) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 24
        + 4L * d * 256 * E
        + 4L * (d * E * H1 + H1)
        + 4L * (H1 * H2 + H2)
        + 4L * (H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += d * 256 * E;
    const float *W1 = p; p += d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, src, E * sizeof(float));
        }

        // Layer 1: (d*E) -> H1
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += emb_concat[v] * W1[v * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: H1 -> H2
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[v * H2 + u];
            h2[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output: H2 -> C
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[u * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```