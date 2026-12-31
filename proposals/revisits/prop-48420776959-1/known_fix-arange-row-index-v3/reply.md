```hypothesis
Positional embedding MLP learns position-specific character n-gram statistics with distributed representations, generalizing better than Kneser-Ney's discrete backoff. Each of the 16 context positions has its own embedding table, concatenated before a ReLU hidden layer. This captures positional patterns (e.g., 'q' at pos 0 predicts 'u' at pos 1) while sharing statistical strength across similar characters via embeddings. If dev accuracy < 0.50, the model lacks capacity or discrete n-gram statistics dominate for this 16-byte context.
```
```python
"""Positional embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Each of the 16 context positions has a separate embedding table (65 chars -> D dim).
Concatenated embeddings (16*D) -> ReLU hidden (H) -> output (65). Adam, deterministic."""
import json, math, struct, sys

import numpy as np

D = 16          # embedding dimension per position
H = 128         # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 128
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
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    assert d == 16
    rng = np.random.default_rng(SEED)

    # Positional embeddings: [d, C, D]
    E = (rng.normal(0, 0.1, (d, C, D))).astype(np.float32)

    # Hidden layer: (d*D) -> H
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)

    # Output layer: H -> C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    def forward(Xb):
        # Xb: [B, d] uint8
        B = Xb.shape[0]
        # Embedding lookup: [B, d, D]
        emb = E[np.arange(d), Xb.T].transpose(1, 0, 2)  # [B, d, D]
        x = emb.reshape(B, d * D)  # [B, d*D]
        h = x @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        logits = h @ W2 + b2
        return logits, h, x, emb

    def softmax_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return (probs / B).astype(np.float32)

    t = 0
    for step in range(max_steps):
        idx = rng.integers(0, n, BATCH)
        Xb, yb = X[idx], y[idx]
        logits, h, x, emb = forward(Xb)
        g_logits = softmax_grad(logits, yb)

        # Output layer grads
        g_W2 = h.T @ g_logits
        g_b2 = g_logits.sum(0)
        g_h = g_logits @ W2.T

        # ReLU grad
        g_h[h <= 0] = 0

        # Hidden layer grads
        g_W1 = x.T @ g_h
        g_b1 = g_h.sum(0)
        g_x = g_h @ W1.T  # [B, d*D]

        # Embedding grads
        g_emb = g_x.reshape(BATCH, d, D)  # [B, d, D]
        g_E = np.zeros_like(E)
        # scatter-add: for each position j, char c, add g_emb[b, j, :] to g_E[j, c, :]
        for j in range(d):
            chars = Xb[:, j]
            np.add.at(g_E[j], chars, g_emb[:, j, :])

        grads = [g_E, g_W1, g_b1, g_W2, g_b2]

        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            if i == 0:  # embeddings: add L2 on embeddings
                gr = gr + L2 * p
            elif i in (1, 3):  # weight matrices
                gr = gr + L2 * p
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, H, C, then E[d][C][D], W1[d*D][H], b1[H], W2[H][C], b2[C]
    magic = 0x50454D31  # "PEM1"
    out = struct.pack("<5i", magic, d, D, H, C)
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Positional Embedding MLP for next-character prediction.
 * ./infer weights.bin in.rec N
 * Weights format: int32 magic(PEM1), d, D, H, C; float32 E[d][C][D], W1[d*D][H], b1[H], W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x50454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0 || C <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * C * D + (long)d * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += (long)d * C * D;
    const float *W1 = p; p += (long)d * D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate positional embeddings
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * C + xi[j]) * D;
            memcpy(emb_concat + j * D, e, D * sizeof(float));
        }

        // Hidden layer: ReLU(emb_concat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + u;  // W1 is [d*D, H] column-major? No, row-major: W1[in_idx * H + u]
            for (int v = 0; v < d * D; v++) {
                sum += emb_concat[v] * W1[v * H + u];
            }
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) {
                sum += h[u] * W2[u * C + c];
            }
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