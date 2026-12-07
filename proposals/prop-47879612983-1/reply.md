```hypothesis
Family: label-attn1 (single-head attention over 16-byte context with positional embeddings).
Why: Character-level language modeling benefits from modeling pairwise interactions between context positions; attention captures variable-range dependencies better than fixed n-grams or position-independent linear models.
Failure signal: If dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost exceeds label-gbdt by >2×, the hypothesis is not validated.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
D = 32          # embedding / attention dimension
H = 64          # feedforward hidden size
EPOCHS = 20
BATCH = 64
LR = 1e-3
L2 = 1e-4
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    probs = softmax(logits, axis=1)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    # Embeddings: [d, 256, D]
    E = rng.normal(0, 1/math.sqrt(D), size=(d, 256, D)).astype(np.float32)
    # Attention projections: Q, K, V each [D, D]
    W_Q = rng.normal(0, 1/math.sqrt(D), size=(D, D)).astype(np.float32)
    W_K = rng.normal(0, 1/math.sqrt(D), size=(D, D)).astype(np.float32)
    W_V = rng.normal(0, 1/math.sqrt(D), size=(D, D)).astype(np.float32)
    # Feedforward: [D, H], [H], [H, C], [C]
    W_ff1 = rng.normal(0, 1/math.sqrt(D), size=(D, H)).astype(np.float32)
    b_ff1 = np.zeros(H, dtype=np.float32)
    W_ff2 = rng.normal(0, 1/math.sqrt(H), size=(H, C)).astype(np.float32)
    b_ff2 = np.zeros(C, dtype=np.float32)

    params = [E, W_Q, W_K, W_V, W_ff1, b_ff1, W_ff2, b_ff2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute byte indices for gathering embeddings
    # We'll do it per batch: for each position, we have 256 possible embeddings.
    # During forward, we can do: embed = E[np.arange(d)[:, None], X_batch.T]  -> (d, B, D) -> transpose to (B, d, D)
    # But careful with memory. We'll write a loop over positions for clarity and memory.

    sqrt_D = math.sqrt(D)
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            B = len(idx)
            Xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)

            # ----- Forward -----
            # Embeddings: (B, d, D)
            embed = np.empty((B, d, D), dtype=np.float32)
            for p in range(d):
                embed[:, p, :] = E[p, Xb[:, p]]

            # Q, K, V: (B, d, D)
            Q = embed @ W_Q
            K = embed @ W_K
            V = embed @ W_V

            # Scores: (B, d, d)
            scores = np.matmul(Q, K.transpose(0, 2, 1)) / sqrt_D
            attn = softmax(scores, axis=2)
            out = np.matmul(attn, V)          # (B, d, D)

            last = out[:, -1, :]              # (B, D)
            h = np.maximum(last @ W_ff1 + b_ff1, 0)   # (B, H)
            logits = h @ W_ff2 + b_ff2        # (B, C)

            # ----- Loss & output gradient -----
            g_logits = cross_entropy_grad(logits, yb)   # (B, C)

            # ----- Backward -----
            # Feedforward
            g_W_ff2 = h.T @ g_logits
            g_b_ff2 = g_logits.sum(axis=0)
            g_h = g_logits @ W_ff2.T
            g_h_pre = g_h * (h > 0)
            g_W_ff1 = last.T @ g_h_pre
            g_b_ff1 = g_h_pre.sum(axis=0)
            g_last = g_h_pre @ W_ff1.T          # (B, D)

            # Attention output
            g_out = np.zeros((B, d, D), dtype=np.float32)
            g_out[:, -1, :] = g_last

            # out = attn @ V
            g_attn = np.matmul(g_out, V.transpose(0, 2, 1))   # (B, d, d)
            g_V = np.matmul(attn.transpose(0, 2, 1), g_out)   # (B, d, D)

            # Softmax gradient
            # g_scores = attn * (g_attn - sum(g_attn * attn, axis=-1, keepdims=True))
            sum_term = np.sum(g_attn * attn, axis=2, keepdims=True)
            g_scores = attn * (g_attn - sum_term)   # (B, d, d)

            # scores = Q @ K^T / sqrt_D
            g_Q = np.matmul(g_scores, K) / sqrt_D   # (B, d, D)
            g_K = np.matmul(g_scores.transpose(0, 2, 1), Q) / sqrt_D  # (B, d, D)

            # Q = embed @ W_Q, etc.
            g_W_Q = np.matmul(embed.transpose(0, 2, 1), g_Q).sum(axis=0)
            g_W_K = np.matmul(embed.transpose(0, 2, 1), g_K).sum(axis=0)
            g_W_V = np.matmul(embed.transpose(0, 2, 1), g_V).sum(axis=0)

            g_embed = g_Q @ W_Q.T + g_K @ W_K.T + g_V @ W_V.T   # (B, d, D)

            # Embedding gradients: accumulate per position and byte value
            g_E = np.zeros_like(E)
            for p in range(d):
                # For each sample, add g_embed[b, p] to g_E[p, Xb[b, p]]
                np.add.at(g_E[p], Xb[:, p], g_embed[:, p, :])

            # L2 regularization gradients
            g_E += L2 * E
            g_W_Q += L2 * W_Q
            g_W_K += L2 * W_K
            g_W_V += L2 * W_V
            g_W_ff1 += L2 * W_ff1
            g_W_ff2 += L2 * W_ff2

            grads = [g_E, g_W_Q, g_W_K, g_W_V, g_W_ff1, g_b_ff1, g_W_ff2, g_b_ff2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Write weights -----
    # Magic: 0x4C415454 ("LATT")
    # Header: magic, d, D, H, C (5 int32)
    header = struct.pack("<5i", 0x4C415454, d, D, H, C)
    # Order: E (d*256*D), W_Q, W_K, W_V (each D*D), W_ff1 (D*H), b_ff1 (H), W_ff2 (H*C), b_ff2 (C)
    body = b""
    body += E.astype("<f4").tobytes()
    body += W_Q.astype("<f4").tobytes()
    body += W_K.astype("<f4").tobytes()
    body += W_V.astype("<f4").tobytes()
    body += W_ff1.astype("<f4").tobytes()
    body += b_ff1.astype("<f4").tobytes()
    body += W_ff2.astype("<f4").tobytes()
    body += b_ff2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x4C415454) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size: header(20) + floats*4
    long expected_floats = (long)d * 256 * D + 3L * D * D + (long)D * H + H + (long)H * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += (long)d * 256 * D;
    const float *W_Q = p; p += (long)D * D;
    const float *W_K = p; p += (long)D * D;
    const float *W_V = p; p += (long)D * D;
    const float *W_ff1 = p; p += (long)D * H;
    const float *b_ff1 = p; p += H;
    const float *W_ff2 = p; p += (long)H * C;
    const float *b_ff2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *embed = malloc(sizeof(float) * d * D);
    float *Q = malloc(sizeof(float) * d * D);
    float *K = malloc(sizeof(float) * d * D);
    float *V = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * d * d);
    float *attn = malloc(sizeof(float) * d * d);
    float *out = malloc(sizeof(float) * d * D);
    float *last = malloc(sizeof(float) * D);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Gather embeddings
        for (int p_idx = 0; p_idx < d; p_idx++) {
            const float *src = E + ((long)p_idx * 256 + xi[p_idx]) * D;
            memcpy(embed + p_idx * D, src, D * sizeof(float));
        }

        // Q = embed * W_Q, etc.
        for (int p_idx = 0; p_idx < d; p_idx++) {
            float *q = Q + p_idx * D;
            float *k_ = K + p_idx * D;
            float *v = V + p_idx * D;
            const float *e = embed + p_idx * D;
            for (int j = 0; j < D; j++) {
                float sum_q = 0, sum_k = 0, sum_v = 0;
                for (int l = 0; l < D; l++) {
                    float wq = W_Q[l * D + j];
                    float wk = W_K[l * D + j];
                    float wv = W_V[l * D + j];
                    sum_q += e[l] * wq;
                    sum_k += e[l] * wk;
                    sum_v += e[l] * wv;
                }
                q[j] = sum_q;
                k_[j] = sum_k;
                v[j] = sum_v;
            }
        }

        // scores = Q * K^T / sqrt(D)
        float inv_sqrt_D = 1.0f / sqrtf((float)D);
        for (int r = 0; r < d; r++) {
            for (int c = 0; c < d; c++) {
                float sum = 0;
                for (int l = 0; l < D; l++) {
                    sum += Q[r * D + l] * K[c * D + l];
                }
                scores[r * d + c] = sum * inv_sqrt_D;
            }
        }

        // Softmax per row
        for (int r = 0; r < d; r++) {
            float maxv = -1e30f;
            for (int c = 0; c < d; c++) {
                float v = scores[r * d + c];
                if (v > maxv) maxv = v;
            }
            float sum = 0;
            for (int c = 0; c < d; c++) {
                float v = expf(scores[r * d + c] - maxv);
                attn[r * d + c] = v;
                sum += v;
            }
            for (int c = 0; c < d; c++) {
                attn[r * d + c] /= sum;
            }
        }

        // out = attn * V
        for (int r = 0; r < d; r++) {
            for (int j = 0; j < D; j++) {
                float sum = 0;
                for (int c = 0; c < d; c++) {
                    sum += attn[r * d + c] * V[c * D + j];
                }
                out[r * D + j] = sum;
            }
        }

        // last row
        memcpy(last, out + (d - 1) * D, D * sizeof(float));

        // Feedforward: h = relu(last * W_ff1 + b_ff1)
        for (int j = 0; j < H; j++) {
            float sum = b_ff1[j];
            for (int l = 0; l < D; l++) {
                sum += last[l] * W_ff1[l * H + j];
            }
            h[j] = sum > 0 ? sum : 0;
        }

        // logits = h * W_ff2 + b_ff2
        for (int c = 0; c < C; c++) {
            float sum = b_ff2[c];
            for (int j = 0; j < H; j++) {
                sum += h[j] * W_ff2[j * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < C; c++) {
            if (logits[c] > best_val) {
                best_val = logits[c];
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }

    free(embed); free(Q); free(K); free(V);
    free(scores); free(attn); free(out);
    free(last); free(h); free(logits);
    return 0;
}
```