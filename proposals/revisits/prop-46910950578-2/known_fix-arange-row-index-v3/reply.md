```hypothesis
Propose label-embmlp: an embedding MLP that treats all 14 features as categorical (256 values each), learns a per-feature embedding (dim=8), concatenates them, and passes through one ReLU hidden layer (32 units) to the output. This captures feature interactions better than linear while staying faster than GBDT. If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 2325 Ir/item (label-mlp16), the hypothesis fails.
```
```python
"""label-embmlp: Embedding MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
All features treated as categorical with 256 values. Embedding dim=8, one hidden layer of 32 ReLU units.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format: magic 0x454D424D, d, embed_dim, H, C; then float32 embeddings[d][256][embed_dim],
W1[(d*embed_dim)][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 8
H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x454D424D  # 'EMBM' little-endian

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize embeddings: [d, 256, embed_dim]
    emb = (rng.uniform(-0.01, 0.01, (d, 256, EMBED_DIM))).astype(np.float32)
    # MLP weights
    in_dim = d * EMBED_DIM
    W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_idx):
        # batch_idx: (B, d) uint8
        B = batch_idx.shape[0]
        # Embedding lookup: (B, d, embed_dim) -> (B, in_dim)
        embs = emb[np.arange(d), batch_idx.T].transpose(1, 0, 2).reshape(B, in_dim)
        hidden = embs @ W1 + b1
        hidden_relu = np.maximum(hidden, 0)
        logits = hidden_relu @ W2 + b2
        return embs, hidden, hidden_relu, logits

    def softmax_cross_entropy_grad(logits, y_batch):
        # logits: (B, C), y_batch: (B,)
        B = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return (probs / B).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            embs, hidden, hidden_relu, logits = forward(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)

            # Gradients
            g_W2 = hidden_relu.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_hidden_relu = g_logits @ W2.T
            g_hidden = g_hidden_relu * (hidden > 0)
            g_W1 = embs.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(axis=0)
            # Embedding gradients: scatter-add
            g_emb = np.zeros_like(emb)
            # g_hidden: (B, H) -> g_embs = g_hidden @ W1.T -> (B, in_dim) -> reshape to (B, d, embed_dim)
            g_embs = (g_hidden @ W1.T).reshape(xb.shape[0], d, EMBED_DIM)
            # For each feature j, add g_embs[:, j, :] to g_emb[j, xb[:, j], :]
            for j in range(d):
                np.add.at(g_emb[j], xb[:, j], g_embs[:, j, :])
            g_emb += L2 * emb

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", MAGIC, d, EMBED_DIM, H, C)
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
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], embed_dim = hd[2], H = hd[3], C = hd[4];
    if (d != 14 || C != 2 || embed_dim <= 0 || H <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long in_dim = (long)d * embed_dim;
    long expected = 20
        + 4L * d * 256 * embed_dim
        + 4L * in_dim * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * embed_dim;
    const float *b1 = W1 + in_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * in_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *output = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * embed_dim;
            memcpy(concat + j * embed_dim, e, embed_dim * sizeof(float));
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < in_dim; m++) sum += concat[m] * W1[(long)m * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            output[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```