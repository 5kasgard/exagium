```hypothesis
A tiny transformer (label-tinyattn) with 64-d embeddings, 1 attention head, and a 256-d feedforward layer.
The 16-byte context is short enough for full self-attention to model arbitrary dependencies, unlike fixed n-grams.
If dev accuracy does not exceed 0.5157 (the reported label-kn score), the hypothesis fails.
```
```python
"""label-tinyattn: tiny transformer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: token_emb(256,64) + pos_emb(16,64) -> 1-head self-attn (64) -> FFN(64->256->64) -> residual -> output(64->65).
Exported weights: magic 0x544E4154, D=64, then float32 arrays in fixed order."""
import json, math, struct, sys

import numpy as np

D = 64
FFN_INNER = 256
SEED, LR, BATCH, EPOCHS = 1, 1e-3, 64, 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x544E4154  # 'TNAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def xavier(fan_in, fan_out, rng):
    return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, L = X.shape  # L=16
    rng = np.random.default_rng(SEED)

    # Parameters
    token_emb = xavier(256, D, rng)
    pos_emb   = xavier(L, D, rng)
    W_q = xavier(D, D, rng); b_q = np.zeros(D, np.float32)
    W_k = xavier(D, D, rng); b_k = np.zeros(D, np.float32)
    W_v = xavier(D, D, rng); b_v = np.zeros(D, np.float32)
    W_o = xavier(D, D, rng); b_o = np.zeros(D, np.float32)
    W_ffn1 = xavier(D, FFN_INNER, rng); b_ffn1 = np.zeros(FFN_INNER, np.float32)
    W_ffn2 = xavier(FFN_INNER, D, rng); b_ffn2 = np.zeros(D, np.float32)
    W_out = xavier(D, C, rng); b_out = np.zeros(C, np.float32)
    # LayerNorm weights (skip for simplicity, use residual only)

    params = [token_emb, pos_emb, W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o,
              W_ffn1, b_ffn1, W_ffn2, b_ffn2, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_batch):
        # x_batch: (B, L) uint8
        B = x_batch.shape[0]
        # Embedding
        tok = token_emb[x_batch]          # (B, L, D)
        pos = pos_emb[None, :, :]         # (1, L, D)
        x = tok + pos                     # (B, L, D)
        # Self-attention
        q = x @ W_q + b_q                 # (B, L, D)
        k = x @ W_k + b_k
        v_ = x @ W_v + b_v
        # Attention scores
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(D)  # (B, L, L)
        attn = softmax(scores)            # (B, L, L)
        attn_out = attn @ v_              # (B, L, D)
        attn_out = attn_out @ W_o + b_o
        x = x + attn_out                  # residual
        # FFN
        ffn1_out = np.maximum(0, x @ W_ffn1 + b_ffn1)  # ReLU
        ffn2_out = ffn1_out @ W_ffn2 + b_ffn2
        x = x + ffn2_out                  # residual
        # Output logits for last position
        logits = x[:, -1, :] @ W_out + b_out  # (B, C)
        return logits, (x, q, k, v_, attn, ffn1_out)

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        probs = softmax(logits)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        grad_logits = probs
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        return loss, grad_logits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward_batch(x_batch)
            loss, grad_logits = loss_and_grad(logits, y_batch)
            epoch_loss += loss * len(idx)
            batches += 1

            # Backprop
            x, q, k, v_, attn, ffn1_out = cache
            B = x.shape[0]
            # Output layer
            grad_W_out = x[:, -1, :].T @ grad_logits
            grad_b_out = grad_logits.sum(0)
            grad_x_last = grad_logits @ W_out.T  # (B, D)
            # Residual 2 (FFN)
            grad_x = np.zeros_like(x)
            grad_x[:, -1, :] += grad_x_last
            grad_ffn2 = grad_x
            grad_W_ffn2 = ffn1_out.transpose(0, 2, 1).reshape(-1, FFN_INNER).T @ grad_ffn2.reshape(-1, D)
            grad_b_ffn2 = grad_ffn2.reshape(-1, D).sum(0)
            grad_ffn1_out = grad_ffn2 @ W_ffn2.T
            # ReLU
            grad_ffn1 = grad_ffn1_out * (ffn1_out > 0)
            grad_W_ffn1 = x.transpose(0, 2, 1).reshape(-1, D).T @ grad_ffn1.reshape(-1, FFN_INNER)
            grad_b_ffn1 = grad_ffn1.reshape(-1, FFN_INNER).sum(0)
            grad_x += grad_ffn1 @ W_ffn1.T
            # Residual 1 (Attention)
            grad_attn_out = grad_x
            grad_W_o = attn_out.transpose(0, 2, 1).reshape(-1, D).T @ grad_attn_out.reshape(-1, D)
            grad_b_o = grad_attn_out.reshape(-1, D).sum(0)
            grad_attn = grad_attn_out @ W_o.T
            # Attention: attn = softmax(scores) @ v_
            grad_v = attn.transpose(0, 2, 1) @ grad_attn  # (B, L, D)
            grad_attn_weights = grad_attn @ v_.transpose(0, 2, 1)  # (B, L, L)
            # Softmax backward
            grad_scores = attn * (grad_attn_weights - (attn * grad_attn_weights).sum(axis=-1, keepdims=True))
            grad_scores /= math.sqrt(D)
            # Scores = q @ k^T
            grad_q = grad_scores @ k
            grad_k = grad_scores.transpose(0, 2, 1) @ q
            # q = x @ W_q + b_q, etc.
            grad_W_q = x.transpose(0, 2, 1).reshape(-1, D).T @ grad_q.reshape(-1, D)
            grad_b_q = grad_q.reshape(-1, D).sum(0)
            grad_W_k = x.transpose(0, 2, 1).reshape(-1, D).T @ grad_k.reshape(-1, D)
            grad_b_k = grad_k.reshape(-1, D).sum(0)
            grad_W_v = x.transpose(0, 2, 1).reshape(-1, D).T @ grad_v.reshape(-1, D)
            grad_b_v = grad_v.reshape(-1, D).sum(0)
            grad_x += grad_q @ W_q.T + grad_k @ W_k.T + grad_v @ W_v.T
            # Embedding gradients
            grad_tok = grad_x
            grad_pos = grad_x.sum(axis=0)
            # Accumulate token_emb gradients via scatter-add
            grad_token_emb = np.zeros_like(token_emb)
            np.add.at(grad_token_emb, x_batch, grad_tok.reshape(-1, D))
            # Adam update
            grads = [grad_token_emb, grad_pos, grad_W_q, grad_b_q, grad_W_k, grad_b_k,
                     grad_W_v, grad_b_v, grad_W_o, grad_b_o,
                     grad_W_ffn1, grad_b_ffn1, grad_W_ffn2, grad_b_ffn2,
                     grad_W_out, grad_b_out]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)
        # print(f"epoch {epoch+1} loss {epoch_loss/n:.4f}", file=sys.stderr)

    # Pack weights
    out = struct.pack("<4i", MAGIC, D, FFN_INNER, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tinyattn inference: ./infer weights.bin in.rec N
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

#define D 64
#define L 16
#define FFN_INNER 256
#define C 65

static void matvec(const float *W, const float *x, float *y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) sum += W[i * cols + j] * x[j];
        y[i] = sum;
    }
}

static void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

static void softmax_inplace(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x544E4154 || hd[1] != D || hd[2] != FFN_INNER || hd[3] != C) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    const float *p = (const float *)(hd + 4);
    const float *token_emb = p; p += 256 * D;
    const float *pos_emb   = p; p += L * D;
    const float *W_q = p; p += D * D; const float *b_q = p; p += D;
    const float *W_k = p; p += D * D; const float *b_k = p; p += D;
    const float *W_v = p; p += D * D; const float *b_v = p; p += D;
    const float *W_o = p; p += D * D; const float *b_o = p; p += D;
    const float *W_ffn1 = p; p += D * FFN_INNER; const float *b_ffn1 = p; p += FFN_INNER;
    const float *W_ffn2 = p; p += FFN_INNER * D; const float *b_ffn2 = p; p += D;
    const float *W_out = p; p += D * C; const float *b_out = p; p += C;
    if (p - (const float *)(hd + 4) != (256*D + L*D + 4*(D*D+D) + D*FFN_INNER+FFN_INNER + FFN_INNER*D+D + D*C+C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_emb[L][D];
    float q[L][D], k[L][D], v[L][D];
    float scores[L][L];
    float attn_out[L][D];
    float ffn1[FFN_INNER];
    float ffn2[D];
    float logits[C];
    float tmp[D];

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if (klen != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, L); return 3; }

        // Embedding
        for (int t = 0; t < L; t++) {
            const float *te = token_emb + xi[t] * D;
            const float *pe = pos_emb + t * D;
            for (int d = 0; d < D; d++) x_emb[t][d] = te[d] + pe[d];
        }

        // Self-attention
        for (int t = 0; t < L; t++) {
            matvec(W_q, x_emb[t], q[t], D, D); for (int d=0;d<D;d++) q[t][d] += b_q[d];
            matvec(W_k, x_emb[t], k[t], D, D); for (int d=0;d<D;d++) k[t][d] += b_k[d];
            matvec(W_v, x_emb[t], v[t], D, D); for (int d=0;d<D;d++) v[t][d] += b_v[d];
        }
        // scores = q @ k^T / sqrt(D)
        for (int i = 0; i < L; i++)
            for (int j = 0; j < L; j++) {
                float sum = 0.0f;
                for (int d = 0; d < D; d++) sum += q[i][d] * k[j][d];
                scores[i][j] = sum / sqrtf(D);
            }
        // softmax per row
        for (int i = 0; i < L; i++) softmax_inplace(scores[i], L);
        // attn_out = scores @ v
        for (int i = 0; i < L; i++)
            for (int d = 0; d < D; d++) {
                float sum = 0.0f;
                for (int j = 0; j < L; j++) sum += scores[i][j] * v[j][d];
                attn_out[i][d] = sum;
            }
        // W_o projection + residual
        for (int t = 0; t < L; t++) {
            matvec(W_o, attn_out[t], tmp, D, D);
            for (int d = 0; d < D; d++) x_emb[t][d] += tmp[d] + b_o[d];
        }

        // FFN (only last position needed for output, but residual needs all)
        // We only need the last position's output for the final logits, but the residual connects all.
        // However, the next layer only uses the last position. We can compute FFN only for last position.
        // But the residual from attention is added to all positions, and the FFN residual is added to all.
        // Since we only need the last position for the output, we can compute FFN only for the last position.
        // However, the training uses residual on all positions. For inference, we can just compute the last position's FFN.
        // But the residual from attention is already in x_emb for all positions. The FFN is applied per position.
        // The output logits use only the last position after the second residual.
        // So we only need to run FFN on the last position.
        int t = L - 1;
        // FFN1
        for (int u = 0; u < FFN_INNER; u++) {
            float sum = b_ffn1[u];
            for (int d = 0; d < D; d++) sum += x_emb[t][d] * W_ffn1[d * FFN_INNER + u];
            ffn1[u] = sum > 0 ? sum : 0.0f;
        }
        // FFN2
        for (int d = 0; d < D; d++) {
            float sum = b_ffn2[d];
            for (int u = 0; u < FFN_INNER; u++) sum += ffn1[u] * W_ffn2[u * D + d];
            ffn2[d] = sum;
        }
        // Residual
        for (int d = 0; d < D; d++) x_emb[t][d] += ffn2[d];

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int d = 0; d < D; d++) sum += x_emb[t][d] * W_out[d * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```