```hypothesis
Family: label-attn1 (single-head self-attention over 16-byte context).  
Why: Character-level language modeling benefits from modeling pairwise dependencies between context positions. A single attention head with position-specific embeddings can learn to weight relevant context dynamically, capturing patterns that fixed n-grams miss. The model is tiny (≈60k parameters) so inference stays fast.  
Failure signal: Dev accuracy ≤ 0.5157 (label‑kn) or instructions/item > 2× label‑linear.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
D = 64                 # embedding / model dimension
SEED = 1
LR = 3e-4
L2 = 1e-4
BATCH = 64
EPOCHS = 60
MAX_SAMPLES = 600000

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

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    # emb: [d, 256, D]
    emb = rng.normal(0, 0.02, (d, 256, D)).astype(np.float32)
    # Attention projections
    Wq = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    Wk = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    Wv = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    Wo = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    # Output classifier
    W_out = rng.normal(0, 0.02, (D, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, Wq, Wk, Wv, Wo, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(EPOCHS, math.ceil(MAX_SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bsz = len(idx)
            x_batch = X[idx]          # (bsz, d)
            y_batch = y[idx]          # (bsz,)

            # Embedding lookup: (bsz, d, D)
            emb_batch = emb[np.arange(d), x_batch.T].transpose(1,0,2)

            # ---- Forward ----
            # Q, K, V: (bsz, d, D)
            Q = emb_batch @ Wq
            K = emb_batch @ Wk
            V = emb_batch @ Wv

            # Attention scores: (bsz, d, d)
            scores = np.matmul(Q, K.transpose(0,2,1)) / math.sqrt(D)
            attn = softmax(scores, axis=-1)          # (bsz, d, d)
            attn_out = np.matmul(attn, V)            # (bsz, d, D)
            attn_out = attn_out @ Wo                 # (bsz, d, D)

            # Residual
            x = emb_batch + attn_out                 # (bsz, d, D)

            # Last position
            last = x[:, -1, :]                       # (bsz, D)

            # Classifier
            logits = last @ W_out + b_out            # (bsz, C)

            # ---- Loss & gradients ----
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(bsz), y_batch] -= 1.0
            grad_logits /= bsz                        # (bsz, C)

            # Classifier grads
            grad_W_out = last.T @ grad_logits         # (D, C)
            grad_b_out = grad_logits.sum(axis=0)      # (C,)
            grad_last = grad_logits @ W_out.T         # (bsz, D)

            # Residual grad
            grad_x = grad_last[:, None, :]            # (bsz, 1, D) -> broadcast to (bsz, d, D) later
            # Actually we need grad for all positions because attention backprop needs full x.
            # But only last position gets gradient from classifier. However, residual adds grad_x to all positions?
            # Wait: x = emb_batch + attn_out. The gradient from classifier only flows to last position of x.
            # So we create grad_x_full = zeros like x, then set last position.
            grad_x_full = np.zeros_like(x)
            grad_x_full[:, -1, :] = grad_last

            # Wo grad
            grad_Wo = attn_out.transpose(0,2,1) @ grad_x_full  # (bsz, D, d) @ (bsz, d, D) -> sum over batch? Actually need sum over batch.
            # Correct: grad_Wo = sum_b (attn_out[b].T @ grad_x_full[b])
            grad_Wo = np.einsum('bdi,bdj->ij', attn_out, grad_x_full)  # (D, D)
            grad_attn_out = grad_x_full @ Wo.T                         # (bsz, d, D)

            # Attention backprop
            # attn_out = attn @ V  -> grad_V = attn.transpose(0,2,1) @ grad_attn_out
            grad_V = np.matmul(attn.transpose(0,2,1), grad_attn_out)   # (bsz, d, D)
            grad_attn = np.matmul(grad_attn_out, V.transpose(0,2,1))   # (bsz, d, d)

            # Softmax backprop
            # attn = softmax(scores)
            # grad_scores = attn * (grad_attn - sum(grad_attn * attn, axis=-1, keepdims=True))
            sum_grad_attn = np.sum(grad_attn * attn, axis=-1, keepdims=True)
            grad_scores = attn * (grad_attn - sum_grad_attn)           # (bsz, d, d)

            # scores = Q @ K^T / sqrt(D)
            # grad_Q = grad_scores @ K / sqrt(D)
            # grad_K = grad_scores.transpose(0,2,1) @ Q / sqrt(D)
            grad_Q = np.matmul(grad_scores, K) / math.sqrt(D)          # (bsz, d, D)
            grad_K = np.matmul(grad_scores.transpose(0,2,1), Q) / math.sqrt(D)  # (bsz, d, D)

            # Q = emb_batch @ Wq, etc.
            grad_Wq = np.einsum('bdi,bdj->ij', emb_batch, grad_Q)      # (D, D)
            grad_Wk = np.einsum('bdi,bdj->ij', emb_batch, grad_K)      # (D, D)
            grad_Wv = np.einsum('bdi,bdj->ij', emb_batch, grad_V)      # (D, D)

            grad_emb_batch = grad_Q @ Wq.T + grad_K @ Wk.T + grad_V @ Wv.T  # (bsz, d, D)

            # Embedding gradients: accumulate per (position, byte)
            # grad_emb_batch shape (bsz, d, D). We need to add to emb[d, 256, D]
            # For each position j, byte value b, add grad_emb_batch[:, j, :] to emb[j, b, :]
            # We'll do a loop over positions (d=16) for simplicity.
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                bytes_j = x_batch[:, j]  # (bsz,)
                # Use np.add.at for accumulation
                np.add.at(grad_emb[j], bytes_j, grad_emb_batch[:, j, :])

            # L2 regularization gradients
            for p, gp in zip(params, [grad_emb, grad_Wq, grad_Wk, grad_Wv, grad_Wo, grad_W_out, grad_b_out]):
                if p.ndim > 1 or (p.ndim == 1 and p is not b_out):
                    gp += L2 * p

            # Adam update
            t += 1
            grads = [grad_emb, grad_Wq, grad_Wk, grad_Wv, grad_Wo, grad_W_out, grad_b_out]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ---- Save weights ----
    # Magic: 0x4154544E ("ATTN" little-endian)
    # Order: d, D, C, then arrays in same order as params list
    out = struct.pack("<4i", 0x4154544E, d, D, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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

static void softmax(float *x, int len) {
    float maxv = x[0];
    for (int i = 1; i < len; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < len; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    for (int i = 0; i < len; i++) x[i] /= sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    long expected = 16
        + (long)d * 256 * D * 4
        + 4L * D * D * 4       // Wq, Wk, Wv, Wo
        + (long)D * C * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += d * 256 * D;
    const float *Wq = p; p += D * D;
    const float *Wk = p; p += D * D;
    const float *Wv = p; p += D * D;
    const float *Wo = p; p += D * D;
    const float *W_out = p; p += D * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_batch = malloc(sizeof(float) * d * D);
    float *Q = malloc(sizeof(float) * d * D);
    float *K = malloc(sizeof(float) * d * D);
    float *V = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * d * d);
    float *attn = malloc(sizeof(float) * d * d);
    float *attn_out = malloc(sizeof(float) * d * D);
    float *x_res = malloc(sizeof(float) * d * D);
    float *last = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * D;
            memcpy(emb_batch + j * D, e, D * sizeof(float));
        }

        // Q = emb_batch @ Wq, etc.
        for (int j = 0; j < d; j++) {
            const float *in = emb_batch + j * D;
            float *q = Q + j * D;
            float *k_ = K + j * D;
            float *v = V + j * D;
            for (int m = 0; m < D; m++) {
                float sum_q = 0, sum_k = 0, sum_v = 0;
                for (int n = 0; n < D; n++) {
                    float w = in[n];
                    sum_q += w * Wq[n * D + m];
                    sum_k += w * Wk[n * D + m];
                    sum_v += w * Wv[n * D + m];
                }
                q[m] = sum_q; k_[m] = sum_k; v[m] = sum_v;
            }
        }

        // scores = Q @ K^T / sqrt(D)
        float scale = 1.0f / sqrtf(D);
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = 0; i2 < d; i2++) {
                float sum = 0;
                for (int m = 0; m < D; m++) sum += Q[i1 * D + m] * K[i2 * D + m];
                scores[i1 * d + i2] = sum * scale;
            }
        }

        // Softmax per row
        for (int i1 = 0; i1 < d; i1++) softmax(scores + i1 * d, d);
        memcpy(attn, scores, d * d * sizeof(float));

        // attn_out = attn @ V
        for (int i1 = 0; i1 < d; i1++) {
            for (int m = 0; m < D; m++) {
                float sum = 0;
                for (int i2 = 0; i2 < d; i2++) sum += attn[i1 * d + i2] * V[i2 * D + m];
                attn_out[i1 * D + m] = sum;
            }
        }

        // attn_out @ Wo
        for (int i1 = 0; i1 < d; i1++) {
            for (int m = 0; m < D; m++) {
                float sum = 0;
                for (int n = 0; n < D; n++) sum += attn_out[i1 * D + n] * Wo[n * D + m];
                x_res[i1 * D + m] = emb_batch[i1 * D + m] + sum; // residual
            }
        }

        // Last position
        memcpy(last, x_res + (d - 1) * D, D * sizeof(float));

        // Classifier
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int m = 0; m < D; m++) sum += last[m] * W_out[m * C + c];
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