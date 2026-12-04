```hypothesis
Family: label-embmlp (Embedding MLP). Learns a shared byte embedding table (256×E), concatenates 16 position embeddings (16E), passes through one ReLU hidden layer (H), then to 65-class output. Shares statistical strength across positions, captures character similarities, and models non-linear context interactions that n-grams miss. Beats Kneser-Ney (0.5157) by learning distributed representations; fails if accuracy ≤0.50 or inference cost >2× label-linear.
```
```python
"""label-embmlp: Embedding + one-hidden-layer MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: 256×E embedding → concat 16 positions (16E) → ReLU(H) → 65 logits.
Adam lr=1e-3, L2=1e-5, batch=128, epochs=min(100, ceil(600000/n)).
Weights: magic 0x454D4231, d=16, E, H, C=65; float32 emb[256][E], W1[16E][H], b1[H], W2[H][65], b2[65]."""
import json, math, struct, sys

import numpy as np

E = 32
H = 256
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 128, 600000, 100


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
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    # Embedding table: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # W1: (d*E) x H
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16) uint8
            yb = y[idx]          # (B,) int64
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, 16, E)
            x_emb = emb[xb]                   # (B, 16, E)
            x_flat = x_emb.reshape(B, -1)     # (B, 16*E)
            h_pre = x_flat @ W1 + b1          # (B, H)
            h = np.maximum(h_pre, 0)          # ReLU
            logits = h @ W2 + b2              # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2           # (H, C)
            grad_b2 = grad_logits.sum(axis=0)               # (C,)
            grad_h = grad_logits @ W2.T                     # (B, H)
            grad_h_pre = grad_h * (h_pre > 0)               # ReLU grad
            grad_W1 = x_flat.T @ grad_h_pre + L2 * W1       # (16E, H)
            grad_b1 = grad_h_pre.sum(axis=0)                # (H,)
            grad_x_flat = grad_h_pre @ W1.T                 # (B, 16E)
            grad_x_emb = grad_x_flat.reshape(B, 16, E)      # (B, 16, E)

            # Embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_x_emb)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, H, C; then emb, W1, b1, W2, b2 (all float32 LE)
    out = struct.pack("<5i", 0x454D4231, d, E, H, C)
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class 0..64).
 * Weights format: magic 0x454D4231, d=16, E, H, C=65 (int32 LE);
 * float32 LE: emb[256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L
        + 4L * (256L * E
              + (long)d * E * H
              + H
              + (long)H * C
              + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * E;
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

        // h_pre = b1
        memcpy(h_pre, b1, H * sizeof(float));
        // Accumulate embeddings: for each position j, add emb[xi[j]] * W1 slice
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            const float *w = W1 + (long)j * E * H;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * w[(long)v * H + u];
                h_pre[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) h[u] = h_pre[u] > 0.0f ? h_pre[u] : 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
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