```hypothesis
Family: label-emblin (embedding + linear). Each of the 16 context positions gets a learned embedding (256 x E), concatenated, then a single linear layer to 65 classes. Captures position-specific byte statistics with far fewer parameters than one-hot linear, and no hidden layer keeps inference fast. Should beat label-linear (0.3375) by learning distributed representations; if dev accuracy ≤ 0.34 or Ir/item > 10000, the idea fails.
```
```python
"""label-emblin: embedding table per position + linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x454D424C ('EMBL'), d=16, E, C=65
  float32 embed[d][256][E]   (d*256*E)
  float32 W_out[d*E][C]      (d*E*C)
  float32 b_out[C]           (C)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 8                 # embedding dimension
SEED = 1
LR = 0.01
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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Embeddings: [d, 256, E]
    embed = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # Output weights: [d*E, C]
    W_out = (rng.normal(0, 0.01, (d * E, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    # Adam state
    m_embed = np.zeros_like(embed)
    v_embed = np.zeros_like(embed)
    m_W = np.zeros_like(W_out)
    v_W = np.zeros_like(W_out)
    m_b = np.zeros_like(b_out)
    v_b = np.zeros_like(b_out)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # Forward: gather embeddings
            # emb_sum[b, j, e] = embed[j, xb[b, j], e]
            emb = embed[np.arange(d)[:, None], xb.T]  # [d, B, E]
            emb = emb.transpose(1, 0, 2).reshape(B, d * E)  # [B, d*E]

            logits = emb @ W_out + b_out  # [B, C]
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Gradient on logits
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Gradients
            grad_W = emb.T @ grad_logits + L2 * W_out
            grad_b = grad_logits.sum(axis=0)
            grad_emb = grad_logits @ W_out.T  # [B, d*E]
            grad_emb = grad_emb.reshape(B, d, E).transpose(1, 0, 2)  # [d, B, E]

            # Scatter-add to embedding gradients
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, (np.arange(d)[:, None], xb.T), grad_emb)

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # Update embed
            m_embed = beta1 * m_embed + (1 - beta1) * grad_embed
            v_embed = beta2 * v_embed + (1 - beta2) * grad_embed * grad_embed
            m_hat = m_embed / (1 - beta1 ** t)
            v_hat = v_embed / (1 - beta2 ** t)
            embed -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Update W_out
            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W_out -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Update b_out
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            m_hat = m_b / (1 - beta1 ** t)
            v_hat = v_b / (1 - beta2 ** t)
            b_out -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x454D424C  # 'EMBL'
    header = struct.pack("<4i", magic, d, E, C)
    out = header + embed.astype("<f4").tobytes() + W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emblin inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d, E, C
 *   float32 embed[d][256][E]
 *   float32 W_out[d*E][C]
 *   float32 b_out[C]
 */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C != 65 || E <= 0 || E > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 4);
    const float *W_out = embed + (long)d * 256 * E;
    const float *b_out = W_out + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * d * E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            float *a = acc + j * E;
            for (int e_idx = 0; e_idx < E; e_idx++) a[e_idx] = e[e_idx];
        }

        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int f = 0; f < d * E; f++) {
            float a = acc[f];
            if (a != 0.0f) {
                const float *w = W_out + (long)f * C;
                for (int c = 0; c < C; c++) scores[c] += a * w[c];
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```