```hypothesis
Family: label-attn (single-head attention over 16-byte context with learned embeddings).
Why: Character-level language modeling benefits from modeling pairwise interactions between context positions; attention provides this with O(16^2) cost, far cheaper than n-gram counts and more expressive than linear models. The 16-byte context is short enough for exact attention to be very fast.
Failure signal: If dev accuracy <= 0.5157 (label-kn) or inference cost > 2x label-linear, the hypothesis is wrong.
```

```python
"""label-attn: single-head attention over 16-byte context with learned embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
D = 64            # embedding dimension
BATCH = 64        # minibatch size
EPOCHS = 30       # training epochs
LR = 0.001        # Adam learning rate
L2 = 1e-5         # weight decay
SEED = 1          # fixed seed for reproducibility
MAGIC = 0x4154544E  # "ATTN" in little-endian ASCII


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def cross_entropy_loss(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    log_probs = logits - logits.max(axis=1, keepdims=True)
    log_probs = log_probs - np.log(np.exp(log_probs).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(B), y].mean()
    # gradient of loss w.r.t logits
    grad = np.exp(log_probs)
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return loss, grad.astype(np.float32)


def forward(params, x_batch):
    """x_batch: (B, 16) uint8 indices. Returns logits (B, C) and cache for backward."""
    E_token, E_pos, W_q, b_q, W_k, b_k, W_v, b_v, W_out, b_out = params
    B = x_batch.shape[0]
    # Embeddings: (B, 16, D)
    h = E_token[x_batch] + E_pos[None, :, :]  # (B, 16, D)
    # Query from last position: (B, D)
    q = h[:, 15] @ W_q + b_q
    # Keys and values for all positions: (B, 16, D)
    k = h @ W_k + b_k
    v = h @ W_v + b_v
    # Attention scores: (B, 16)
    scores = (q[:, None, :] * k).sum(axis=-1) / math.sqrt(D)
    attn = softmax(scores, axis=1)  # (B, 16)
    # Context vector: (B, D)
    c = (attn[:, :, None] * v).sum(axis=1)
    # Output logits: (B, C)
    logits = c @ W_out + b_out
    cache = (h, q, k, v, scores, attn, c)
    return logits, cache


def backward(params, cache, grad_logits, x_batch):
    """Compute gradients for all parameters. Returns list of grads same shape as params."""
    E_token, E_pos, W_q, b_q, W_k, b_k, W_v, b_v, W_out, b_out = params
    h, q, k, v, scores, attn, c = cache
    B = x_batch.shape[0]
    # Gradient w.r.t output layer
    grad_W_out = c.T @ grad_logits  # (D, C)
    grad_b_out = grad_logits.sum(axis=0)  # (C,)
    grad_c = grad_logits @ W_out.T  # (B, D)

    # Gradient w.r.t context vector -> attention weights and values
    grad_attn = (grad_c[:, None, :] * v).sum(axis=-1)  # (B, 16)
    grad_v = attn[:, :, None] * grad_c[:, None, :]  # (B, 16, D)

    # Gradient w.r.t scores (softmax backward)
    grad_scores = attn * (grad_attn - (attn * grad_attn).sum(axis=1, keepdims=True))  # (B, 16)

    # Gradient w.r.t q, k (scores = (q * k).sum / sqrt(D))
    scale = 1.0 / math.sqrt(D)
    grad_q = (grad_scores[:, :, None] * k).sum(axis=1) * scale  # (B, D)
    grad_k = grad_scores[:, :, None] * q[:, None, :] * scale  # (B, 16, D)

    # Gradient w.r.t W_q, b_q
    grad_W_q = h[:, 15].T @ grad_q  # (D, D)
    grad_b_q = grad_q.sum(axis=0)  # (D,)

    # Gradient w.r.t W_k, b_k
    grad_W_k = h.transpose(0, 2, 1) @ grad_k  # (B, D, 16) @ (B, 16, D) -> sum over B -> (D, D)
    grad_W_k = grad_W_k.sum(axis=0)
    grad_b_k = grad_k.sum(axis=(0, 1))  # (D,)

    # Gradient w.r.t W_v, b_v
    grad_W_v = h.transpose(0, 2, 1) @ grad_v
    grad_W_v = grad_W_v.sum(axis=0)
    grad_b_v = grad_v.sum(axis=(0, 1))  # (D,)

    # Gradient w.r.t h (from q, k, v)
    grad_h = np.zeros_like(h, dtype=np.float32)
    # from q (only position 15)
    grad_h[:, 15] += grad_q @ W_q.T
    # from k
    grad_h += grad_k @ W_k.T
    # from v
    grad_h += grad_v @ W_v.T

    # Gradient w.r.t E_token and E_pos
    grad_E_token = np.zeros_like(E_token, dtype=np.float32)
    grad_E_pos = np.zeros_like(E_pos, dtype=np.float32)
    for i in range(16):
        idx = x_batch[:, i]
        np.add.at(grad_E_token, idx, grad_h[:, i])
        grad_E_pos[i] += grad_h[:, i].sum(axis=0)

    # Add L2 regularization gradients
    for p, g in zip(params, [grad_E_token, grad_E_pos, grad_W_q, grad_b_q, grad_W_k, grad_b_k,
                              grad_W_v, grad_b_v, grad_W_out, grad_b_out]):
        if p.ndim == 2:  # weight matrices
            g += L2 * p

    return [grad_E_token, grad_E_pos, grad_W_q, grad_b_q, grad_W_k, grad_b_k,
            grad_W_v, grad_b_v, grad_W_out, grad_b_out]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    # Load all training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Deterministic RNG
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    E_token = (rng.normal(0, 0.02, (256, D))).astype(np.float32)
    E_pos = (rng.normal(0, 0.02, (16, D))).astype(np.float32)
    W_q = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    b_q = np.zeros(D, dtype=np.float32)
    W_k = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    b_k = np.zeros(D, dtype=np.float32)
    W_v = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    b_v = np.zeros(D, dtype=np.float32)
    W_out = (rng.normal(0, 0.02, (D, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [E_token, E_pos, W_q, b_q, W_k, b_k, W_v, b_v, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward(params, x_batch)
            loss, grad_logits = cross_entropy_loss(logits, y_batch)
            epoch_loss += loss * len(idx)
            batches += 1
            grads = backward(params, cache, grad_logits, x_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional: print progress
        # print(f"epoch {epoch+1}: loss={epoch_loss/n:.4f}", file=sys.stderr)

    # Pack weights into binary format
    # Layout: magic, d, D, C, reserved; then all float32 arrays in order:
    # E_token (256*D), E_pos (16*D), W_q (D*D), b_q (D), W_k (D*D), b_k (D),
    # W_v (D*D), b_v (D), W_out (D*C), b_out (C)
    header = struct.pack("<5i", MAGIC, d, D, C, 0)
    arrays = [E_token, E_pos, W_q, b_q, W_k, b_k, W_v, b_v, W_out, b_out]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-attn inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size: header(20) + floats * (256*D + 16*D + 3*D*D + 3*D + D*C + C)
    long expected = 20 + 4L * (256L*D + 16L*D + 3L*D*D + 3L*D + (long)D*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E_token = p; p += 256 * D;
    const float *E_pos = p; p += 16 * D;
    const float *W_q = p; p += D * D;
    const float *b_q = p; p += D;
    const float *W_k = p; p += D * D;
    const float *b_k = p; p += D;
    const float *W_v = p; p += D * D;
    const float *b_v = p; p += D;
    const float *W_out = p; p += D * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers (stack allocated, max D=256)
    float h[16][256];       // max D=256, but we only use D
    float q[256];
    float k_buf[16][256];
    float v_buf[16][256];
    float scores[16];
    float attn[16];
    float c[256];
    float logits[65];       // C=65

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embeddings: h[pos][d] = E_token[byte] + E_pos[pos]
        for (int j = 0; j < d; j++) {
            const float *et = E_token + xi[j] * D;
            const float *ep = E_pos + j * D;
            for (int u = 0; u < D; u++) h[j][u] = et[u] + ep[u];
        }

        // Query from last position (index 15)
        for (int u = 0; u < D; u++) {
            float sum = b_q[u];
            for (int v = 0; v < D; v++) sum += h[15][v] * W_q[v * D + u];
            q[u] = sum;
        }

        // Keys and values for all positions
        for (int j = 0; j < d; j++) {
            for (int u = 0; u < D; u++) {
                float sum_k = b_k[u];
                float sum_v = b_v[u];
                for (int v = 0; v < D; v++) {
                    sum_k += h[j][v] * W_k[v * D + u];
                    sum_v += h[j][v] * W_v[v * D + u];
                }
                k_buf[j][u] = sum_k;
                v_buf[j][u] = sum_v;
            }
        }

        // Attention scores
        float max_score = -1e30f;
        for (int j = 0; j < d; j++) {
            float dot = 0.0f;
            for (int u = 0; u < D; u++) dot += q[u] * k_buf[j][u];
            scores[j] = dot / sqrtf((float)D);
            if (scores[j] > max_score) max_score = scores[j];
        }

        // Softmax
        float sum_exp = 0.0f;
        for (int j = 0; j < d; j++) {
            attn[j] = expf(scores[j] - max_score);
            sum_exp += attn[j];
        }
        for (int j = 0; j < d; j++) attn[j] /= sum_exp;

        // Context vector
        for (int u = 0; u < D; u++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += attn[j] * v_buf[j][u];
            c[u] = sum;
        }

        // Output logits
        for (int cl = 0; cl < C; cl++) {
            float sum = b_out[cl];
            for (int u = 0; u < D; u++) sum += c[u] * W_out[u * C + cl];
            logits[cl] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```