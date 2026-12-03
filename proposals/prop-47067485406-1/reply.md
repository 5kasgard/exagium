```hypothesis
Family: label-embed — position-specific character embeddings (16×256×E) fed into a single ReLU hidden layer (H units) and a linear output layer (65 classes).
Why it should beat label-kn: Kneser-Ney is a discrete n-gram model that cannot generalize across similar characters (e.g., vowels, punctuation). Learned embeddings share statistical strength across the 65-character alphabet, while position-specific tables preserve the strong positional n-gram statistics of 16-byte context. A ReLU layer on top captures non-linear interactions (e.g., "qu" → 'e') that linear models miss.
Failure signal: dev accuracy ≤ 0.5157 (label-kn), showing embeddings add no value over smoothed n-grams for this context length.
```
```python
"""label-embed: position-specific character embeddings + 1 ReLU hidden layer for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Weights format (little-endian):
  magic=0x454D4244 ("DBME"), d=16, E, H, C=65 (int32)
  emb[d][256][E] (float32), W1[d*E][H] (float32), b1[H] (float32), W2[H][C] (float32), b2[C] (float32)
"""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dimension per position
H = 64         # hidden units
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier init for embeddings: uniform(-sqrt(6/(256+E)), sqrt(6/(256+E)))
    lim_emb = math.sqrt(6.0 / (256 + E))
    emb = rng.uniform(-lim_emb, lim_emb, (d, 256, E)).astype(np.float32)

    # Hidden layer: (d*E) -> H
    lim1 = math.sqrt(6.0 / (d * E + H))
    W1 = rng.uniform(-lim1, lim1, (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)

    # Output layer: H -> C
    lim2 = math.sqrt(6.0 / (H + C))
    W2 = rng.uniform(-lim2, lim2, (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Embedding lookup: (bs, d, E)
            x_emb = emb[:, xb, :]                 # (d, bs, E)
            x_emb = np.transpose(x_emb, (1, 0, 2))  # (bs, d, E)
            x_flat = x_emb.reshape(bs, d * E)       # (bs, d*E)

            # Hidden layer with ReLU
            h_pre = x_flat @ W1 + b1                # (bs, H)
            h = np.maximum(h_pre, 0)

            # Output logits
            logits = h @ W2 + b2                    # (bs, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_out = (probs / bs).astype(np.float32)   # (bs, C)

            # Gradients
            grad_W2 = h.T @ grad_out + L2 * W2        # (H, C)
            grad_b2 = grad_out.sum(axis=0)            # (C,)

            grad_h = grad_out @ W2.T                  # (bs, H)
            grad_h_pre = grad_h * (h_pre > 0)         # ReLU backward

            grad_W1 = x_flat.T @ grad_h_pre + L2 * W1  # (d*E, H)
            grad_b1 = grad_h_pre.sum(axis=0)          # (H,)

            # Embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)             # (d, 256, E)
            # grad_x_flat = grad_h_pre @ W1.T         # (bs, d*E)
            # Reshape to (bs, d, E) and scatter
            grad_x_emb = (grad_h_pre @ W1.T).reshape(bs, d, E)  # (bs, d, E)
            for j in range(d):
                # xb[:, j] are the byte indices for position j (bs,)
                np.add.at(grad_emb[j], xb[:, j], grad_x_emb[:, j, :])

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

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
    # magic, d, E, H, C
    header = struct.pack("<5i", 0x454D4244, d, E, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output: 1 byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D4244, d, E, H, C
 *   float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20L
        + (long)d * 256 * E * 4
        + (long)d * E * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_pre = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear layer: h_pre = emb[xi] @ W1 + b1
        for (int u = 0; u < H; u++) h_pre[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * W1[((long)j * E + v) * H + u];
                h_pre[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) h[u] = h_pre[u] > 0.0f ? h_pre[u] : 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu != 0.0f) {
                for (int c = 0; c < C; c++) logits[c] += hu * W2[(long)u * C + c];
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```