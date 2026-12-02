```hypothesis
Family: label-rnn (simple Elman RNN with shared embeddings).
Why: Character-level language modeling benefits from sequential processing and parameter sharing across positions. An RNN with tanh activation captures variable-length dependencies within the 16-byte context, while shared embeddings generalize across the 65-character vocabulary. This should outperform fixed-order n-grams (like Kneser-Ney) by learning distributed representations and longer-range patterns.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 2× label-linear.
```

```python
"""label-rnn: Simple Elman RNN with shared embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: embed_dim=64, hidden_dim=128, output_dim=65 (classes).
Input: 16 bytes (0-255). Weights: embed[256,64], W_xh[128,64], W_hh[128,128], b_h[128], W_hy[65,128], b_y[65].
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=50, grad clip 1.0.
Export: magic 0x524E4E01, dims, then row-major float32 matrices."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 64
HIDDEN_DIM = 128
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
CLIP = 1.0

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
    n, seq_len = X.shape
    assert seq_len == 16
    C = card["classes"]
    assert C == 65

    rng = np.random.default_rng(SEED)
    # He initialization for tanh
    embed = (rng.normal(0, math.sqrt(1.0 / EMBED_DIM), (256, EMBED_DIM))).astype(np.float32)
    W_xh = (rng.normal(0, math.sqrt(1.0 / EMBED_DIM), (HIDDEN_DIM, EMBED_DIM))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(1.0 / HIDDEN_DIM), (HIDDEN_DIM, HIDDEN_DIM))).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, np.float32)
    W_hy = (rng.normal(0, math.sqrt(1.0 / HIDDEN_DIM), (C, HIDDEN_DIM))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_batch):
        """x_batch: (B, 16) uint8 -> returns logits (B, C), hidden states (B, 16, H) for backprop"""
        B = x_batch.shape[0]
        h = np.zeros((B, HIDDEN_DIM), np.float32)
        h_seq = np.zeros((B, seq_len, HIDDEN_DIM), np.float32)
        for step in range(seq_len):
            x_emb = embed[x_batch[:, step]]  # (B, E)
            h = np.tanh(x_emb @ W_xh.T + h @ W_hh.T + b_h)
            h_seq[:, step] = h
        logits = h @ W_hy.T + b_y
        return logits, h_seq

    def loss_and_grad(x_batch, y_batch):
        B = x_batch.shape[0]
        logits, h_seq = forward_batch(x_batch)
        # stable softmax
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # cross-entropy
        log_probs = np.log(probs + 1e-12)
        loss = -log_probs[np.arange(B), y_batch].mean()
        # gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # gradients for output layer
        h_last = h_seq[:, -1]
        dW_hy = dlogits.T @ h_last
        db_y = dlogits.sum(axis=0)
        # backprop through time
        dh_next = dlogits @ W_hy  # (B, H)
        dW_xh = np.zeros_like(W_xh)
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        dembed = np.zeros_like(embed)
        for step in reversed(range(seq_len)):
            h = h_seq[:, step]
            dh = dh_next * (1 - h * h)  # tanh derivative
            db_h += dh.sum(axis=0)
            if step == 0:
                h_prev = np.zeros_like(h)
            else:
                h_prev = h_seq[:, step-1]
            dW_hh += dh.T @ h_prev
            x_emb = embed[x_batch[:, step]]
            dW_xh += dh.T @ x_emb
            # gradient w.r.t embedding
            dx_emb = dh @ W_xh
            # accumulate embedding gradients
            for b in range(B):
                dembed[x_batch[b, step]] += dx_emb[b]
            dh_next = dh @ W_hh
        # L2 regularization
        for p, dp in zip(params, [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]):
            dp += L2 * p
        # clip gradients
        grad_norm = math.sqrt(sum((g**2).sum() for g in [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]))
        if grad_norm > CLIP:
            scale = CLIP / grad_norm
            for g in [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]:
                g *= scale
        return loss, [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]

    order = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            loss, grads = loss_and_grad(x_batch, y_batch)
            epoch_loss += loss
            batches += 1
            t += 1
            # Adam update
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # print(f"epoch {epoch+1} loss {epoch_loss/batches:.4f}", file=sys.stderr)

    # pack weights
    magic = 0x524E4E01  # "RNN\1"
    header = struct.pack("<5i", magic, EMBED_DIM, HIDDEN_DIM, C, 256)
    body = b""
    for p in params:
        body += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index (argmax).
 * Weights format: magic(0x524E4E01), embed_dim, hidden_dim, classes, vocab_size;
 * then row-major float32: embed[vocab][embed], W_xh[hidden][embed], W_hh[hidden][hidden],
 * b_h[hidden], W_hy[classes][hidden], b_y[classes]. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], V = hd[4];
    if (C != 65 || V != 256 || E != 64 || H != 128) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L*V*E + 4L*H*E + 4L*H*H + 4L*H
        + 4L*C*H + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *embed = (const float*)(hd + 5);
    const float *W_xh = embed + V*E;
    const float *W_hh = W_xh + H*E;
    const float *b_h = W_hh + H*H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + C*H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float)); // for x_emb @ W_xh.T

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H*sizeof(float));
        for (int step = 0; step < 16; step++) {
            // x_emb = embed[xi[step]]
            const float *x_emb = embed + xi[step]*E;
            // tmp = x_emb @ W_xh.T  (H)
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_xh[j*E + e];
                tmp[j] = sum;
            }
            // h = h @ W_hh.T + tmp + b_h
            for (int j = 0; j < H; j++) {
                float sum = tmp[j] + b_h[j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[j*H + k];
                h[j] = tanhf(sum);
            }
        }
        // logits = h @ W_hy.T + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[c*H + j];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```