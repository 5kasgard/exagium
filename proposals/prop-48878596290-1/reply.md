```hypothesis
Family: label-attn (single-layer multi-head self-attention over 16-byte context).
Why: Character-level language modeling benefits from modeling pairwise interactions across the whole context window. A tiny attention layer (d_model=32, 2 heads) adds only ~15k parameters, trains in seconds on CPU, and captures dependencies that n-grams and linear models miss. The ReLU after attention adds non-linearity for the final classifier.
Failure signal: If dev accuracy stays ≤0.5157 (Kneser-Ney), the model is too shallow or the context is too noisy for attention to help without more layers/data.
```

```python
"""label-attn: single-layer multi-head self-attention for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: token_emb(256,32) + pos_emb(16,32) -> MHA(2 heads, head_dim=16) -> residual+ReLU -> linear(32->65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  magic(0x4154544E), d_model, n_heads, n_layers, vocab, ctx_len, n_classes
  token_emb[256*d_model], pos_emb[16*d_model],
  W_qkv[d_model*3*d_model], W_out[d_model*d_model],
  W_fc[d_model*65], b_fc[65]
All float32."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning on the tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
D_MODEL = 32
N_HEADS = 2
HEAD_DIM = D_MODEL // N_HEADS
CTX_LEN = 16
VOCAB = 256
N_CLASSES = 65
MAGIC = 0x4154544E  # "ATTN"

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def xavier_uniform(shape):
    limit = math.sqrt(6.0 / sum(shape))
    return rng.uniform(-limit, limit, shape).astype(np.float32)

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    probs = softmax(logits, axis=1)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == CTX_LEN
    assert card["classes"] == N_CLASSES

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, CTX_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Initialize weights
    token_emb = xavier_uniform((VOCAB, D_MODEL))
    pos_emb = xavier_uniform((CTX_LEN, D_MODEL))
    W_qkv = xavier_uniform((D_MODEL, 3 * D_MODEL))
    W_out = xavier_uniform((D_MODEL, D_MODEL))
    W_fc = xavier_uniform((D_MODEL, N_CLASSES))
    b_fc = np.zeros(N_CLASSES, dtype=np.float32)

    params = [token_emb, pos_emb, W_qkv, W_out, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # ----- Forward -----
            # Embeddings
            tok = token_emb[xb]                     # (B, 16, 32)
            x = tok + pos_emb                       # (B, 16, 32)

            # Multi-head attention
            qkv = x @ W_qkv                         # (B, 16, 96)
            qkv = qkv.reshape(B, CTX_LEN, N_HEADS, 3 * HEAD_DIM)
            q, k, v = np.split(qkv, 3, axis=-1)     # each (B, 16, 2, 16)
            q = q.transpose(0, 2, 1, 3)             # (B, 2, 16, 16)
            k = k.transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)

            scale = 1.0 / math.sqrt(HEAD_DIM)
            attn_scores = (q @ k.transpose(0, 1, 3, 2)) * scale   # (B, 2, 16, 16)
            attn_weights = softmax(attn_scores, axis=-1)           # (B, 2, 16, 16)
            attn_out = attn_weights @ v                            # (B, 2, 16, 16)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, CTX_LEN, D_MODEL)  # (B, 16, 32)
            attn_out = attn_out @ W_out                            # (B, 16, 32)

            # Residual + ReLU
            x = x + attn_out
            h = np.maximum(x, 0.0)                 # (B, 16, 32)

            # Last position classifier
            last = h[:, -1, :]                     # (B, 32)
            logits = last @ W_fc + b_fc            # (B, 65)

            # ----- Loss & grad -----
            g_logits = cross_entropy_grad(logits, yb)   # (B, 65)

            # Backprop through classifier
            g_last = g_logits @ W_fc.T                 # (B, 32)
            g_W_fc = last.T @ g_logits                 # (32, 65)
            g_b_fc = g_logits.sum(axis=0)              # (65,)

            # Backprop through ReLU and residual
            g_h = g_last[:, None, :]                   # (B, 1, 32) -> broadcast to (B, 16, 32)
            g_h = np.tile(g_h, (1, CTX_LEN, 1))
            g_h = g_h * (h > 0).astype(np.float32)     # ReLU grad

            # Backprop through attention output projection
            g_attn_out = g_h @ W_out.T                 # (B, 16, 32)
            g_W_out = attn_out.reshape(-1, D_MODEL).T @ g_attn_out.reshape(-1, D_MODEL)  # (32, 32)

            # Backprop through attention (simplified: treat as single matrix)
            # Reshape for head split
            g_attn_out_heads = g_attn_out.reshape(B, CTX_LEN, N_HEADS, HEAD_DIM).transpose(0, 2, 1, 3)  # (B, 2, 16, 16)

            # Gradient w.r.t v
            g_v = attn_weights.transpose(0, 1, 3, 2) @ g_attn_out_heads  # (B, 2, 16, 16)

            # Gradient w.r.t attn_weights
            g_attn_w = g_attn_out_heads @ v.transpose(0, 1, 3, 2)  # (B, 2, 16, 16)

            # Softmax gradient
            g_scores = attn_weights * (g_attn_w - (attn_weights * g_attn_w).sum(axis=-1, keepdims=True)) * scale

            # Gradient w.r.t q and k
            g_q = g_scores @ k
            g_k = g_scores.transpose(0, 1, 3, 2) @ q

            # Combine q,k,v gradients
            g_q = g_q.transpose(0, 2, 1, 3).reshape(B, CTX_LEN, N_HEADS * HEAD_DIM)
            g_k = g_k.transpose(0, 2, 1, 3).reshape(B, CTX_LEN, N_HEADS * HEAD_DIM)
            g_v = g_v.transpose(0, 2, 1, 3).reshape(B, CTX_LEN, N_HEADS * HEAD_DIM)
            g_qkv = np.concatenate([g_q, g_k, g_v], axis=-1)  # (B, 16, 96)

            # Gradient w.r.t W_qkv
            g_W_qkv = x.reshape(-1, D_MODEL).T @ g_qkv.reshape(-1, 3 * D_MODEL)  # (32, 96)

            # Gradient w.r.t x (input to attention)
            g_x_attn = g_qkv @ W_qkv.T  # (B, 16, 32)

            # Gradient w.r.t x (residual connection)
            g_x = g_x_attn + g_h  # (B, 16, 32)

            # Gradient w.r.t token_emb and pos_emb
            g_tok = g_x
            g_pos = g_x.sum(axis=0)  # (16, 32)

            # Scatter-add for token_emb
            g_token_emb = np.zeros_like(token_emb)
            np.add.at(g_token_emb, xb.reshape(-1), g_tok.reshape(-1, D_MODEL))

            # ----- L2 regularization gradients -----
            g_token_emb += L2 * token_emb
            g_pos += L2 * pos_emb
            g_W_qkv += L2 * W_qkv
            g_W_out += L2 * W_out
            g_W_fc += L2 * W_fc

            grads = [g_token_emb, g_pos, g_W_qkv, g_W_out, g_W_fc, g_b_fc]

            # ----- Adam update -----
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Save weights -----
    out = struct.pack("<7i", MAGIC, D_MODEL, N_HEADS, 1, VOCAB, CTX_LEN, N_CLASSES)
    out += token_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W_qkv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-attn inference: ./infer weights.bin in.rec N
 * Single-layer multi-head self-attention (2 heads, d_model=32).
 * Input record: 16 bytes. Output: 1 byte class index (0..64). */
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

static void softmax(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_model = hd[1], n_heads = hd[2], n_layers = hd[3], vocab = hd[4], ctx_len = hd[5], n_classes = hd[6];
    if (d_model != 32 || n_heads != 2 || n_layers != 1 || vocab != 256 || ctx_len != 16 || n_classes != 65) {
        fprintf(stderr, "unexpected architecture dims\n"); return 3;
    }
    int head_dim = d_model / n_heads;  // 16
    const float *p = (const float *)(hd + 7);
    const float *token_emb = p; p += vocab * d_model;
    const float *pos_emb = p; p += ctx_len * d_model;
    const float *W_qkv = p; p += d_model * 3 * d_model;
    const float *W_out = p; p += d_model * d_model;
    const float *W_fc = p; p += d_model * n_classes;
    const float *b_fc = p; p += n_classes;

    // Expected weight bytes: 7*4 + (256*32 + 16*32 + 32*96 + 32*32 + 32*65 + 65)*4 = 28 + 14945*4 = 59808
    if (nw != 28 + (vocab*d_model + ctx_len*d_model + d_model*3*d_model + d_model*d_model + d_model*n_classes + n_classes)*4) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers (max batch=1, so fixed sizes)
    float x_emb[16][32];
    float qkv[16][96];
    float q[2][16][16], k[2][16][16], v[2][16][16];
    float attn_scores[2][16][16];
    float attn_out[16][32];
    float h[16][32];
    float last[32];
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != ctx_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, ctx_len); return 3; }

        // Embedding + positional
        for (int t = 0; t < ctx_len; t++) {
            const float *te = token_emb + xi[t] * d_model;
            const float *pe = pos_emb + t * d_model;
            for (int d = 0; d < d_model; d++) x_emb[t][d] = te[d] + pe[d];
        }

        // QKV projection
        for (int t = 0; t < ctx_len; t++) {
            for (int j = 0; j < 3*d_model; j++) {
                float sum = 0.0f;
                for (int d = 0; d < d_model; d++) sum += x_emb[t][d] * W_qkv[d * (3*d_model) + j];
                qkv[t][j] = sum;
            }
        }

        // Split heads
        for (int t = 0; t < ctx_len; t++) {
            for (int h = 0; h < n_heads; h++) {
                for (int d = 0; d < head_dim; d++) {
                    q[h][t][d] = qkv[t][h * 3*head_dim + d];
                    k[h][t][d] = qkv[t][h * 3*head_dim + head_dim + d];
                    v[h][t][d] = qkv[t][h * 3*head_dim + 2*head_dim + d];
                }
            }
        }

        // Attention per head
        float scale = 1.0f / sqrtf((float)head_dim);
        for (int h = 0; h < n_heads; h++) {
            // scores = Q K^T * scale
            for (int i = 0; i < ctx_len; i++) {
                for (int j = 0; j < ctx_len; j++) {
                    float sum = 0.0f;
                    for (int d = 0; d < head_dim; d++) sum += q[h][i][d] * k[h][j][d];
                    attn_scores[h][i][j] = sum * scale;
                }
                softmax(attn_scores[h][i], ctx_len);
            }
            // attn_out = scores * V
            for (int i = 0; i < ctx_len; i++) {
                for (int d = 0; d < head_dim; d++) {
                    float sum = 0.0f;
                    for (int j = 0; j < ctx_len; j++) sum += attn_scores[h][i][j] * v[h][j][d];
                    // accumulate into attn_out (will project later)
                    // store temporarily in attn_out's head slice
                    attn_out[i][h * head_dim + d] = sum;
                }
            }
        }

        // Output projection
        for (int t = 0; t < ctx_len; t++) {
            for (int d = 0; d < d_model; d++) {
                float sum = 0.0f;
                for (int j = 0; j < d_model; j++) sum += attn_out[t][j] * W_out[j * d_model + d];
                attn_out[t][d] = sum;
            }
        }

        // Residual + ReLU
        for (int t = 0; t < ctx_len; t++) {
            for (int d = 0; d < d_model; d++) {
                float val = x_emb[t][d] + attn_out[t][d];
                h[t][d] = val > 0.0f ? val : 0.0f;
            }
        }

        // Last position -> classifier
        for (int d = 0; d < d_model; d++) last[d] = h[ctx_len - 1][d];
        for (int c = 0; c < n_classes; c++) {
            float sum = b_fc[c];
            for (int d = 0; d < d_model; d++) sum += last[d] * W_fc[d * n_classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```