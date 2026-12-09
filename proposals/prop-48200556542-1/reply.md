```hypothesis
We propose a small Elman RNN with character embeddings (emb_dim=32, hidden_dim=64) trained with cross‑entropy and Adam. The RNN processes the 16‑byte context sequentially, capturing sequential dependencies that n‑gram models like Kneser‑Ney approximate with finite order. The recurrent structure allows modeling longer‑range patterns within the fixed context, while the embedding layer reduces input dimensionality. If the model does not exceed Kneser‑Ney’s dev accuracy (0.5157) or its inference cost exceeds label‑gbdt’s (~130k Ir/item), the hypothesis fails.
```

```python
"""RNN family for next‑character prediction on tinyshakespeare.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy + stdlib only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all data)
EMB_DIM = 32
HIDDEN_DIM = 64
BATCH = 64
LR = 1e-3
L2 = 1e-5
EPOCHS = 30
SEED = 1

MAGIC = 0x524E4E31  # "RNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    vocab_size = card["classes"]
    context_len = card["input"]["bytes"]
    assert context_len == 16

    # Build byte -> class index mapping
    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, context_len)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # Convert to class indices
    X = byte_to_idx[X_bytes].astype(np.int32)
    y = byte_to_idx[y_bytes].astype(np.int32)
    n = X.shape[0]

    # Parameters (float32)
    rng = np.random.default_rng(SEED)
    E = (rng.normal(0, 0.01, (vocab_size, EMB_DIM))).astype(np.float32)
    W_xh = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (HIDDEN_DIM, EMB_DIM))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / HIDDEN_DIM), (HIDDEN_DIM, HIDDEN_DIM))).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W_hy = (rng.normal(0, math.sqrt(2.0 / HIDDEN_DIM), (vocab_size, HIDDEN_DIM))).astype(np.float32)
    b_y = np.zeros(vocab_size, dtype=np.float32)

    params = [E, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_idx):
        """x_idx: (B, 16) int32. Returns logits (B, V), caches for backward."""
        B = x_idx.shape[0]
        # Embedding lookup
        x_emb = E[x_idx]  # (B, 16, EMB_DIM)
        h = np.zeros((B, HIDDEN_DIM), dtype=np.float32)
        h_cache = np.zeros((B, 16, HIDDEN_DIM), dtype=np.float32)
        for step in range(16):
            x_t = x_emb[:, step, :]  # (B, EMB_DIM)
            h = np.tanh(x_t @ W_xh.T + h @ W_hh.T + b_h)
            h_cache[:, step, :] = h
        logits = h @ W_hy.T + b_y
        return logits, x_emb, h_cache

    def loss_and_grad(x_idx, y_idx):
        B = x_idx.shape[0]
        logits, x_emb, h_cache = forward_batch(x_idx)
        # Softmax + cross‑entropy
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_idx] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs
        dlogits[np.arange(B), y_idx] -= 1.0
        dlogits /= B

        # Output layer gradients
        h_final = h_cache[:, -1, :]
        dW_hy = dlogits.T @ h_final + L2 * W_hy
        db_y = dlogits.sum(axis=0)
        dh = dlogits @ W_hy

        # Backprop through time
        dW_xh = np.zeros_like(W_xh)
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        dE = np.zeros_like(E)
        dh_next = dh
        for step in reversed(range(16)):
            h_t = h_cache[:, step, :]
            h_prev = h_cache[:, step - 1, :] if step > 0 else np.zeros_like(h_t)
            x_t = x_emb[:, step, :]
            x_t_idx = x_idx[:, step]

            dtanh = dh_next * (1.0 - h_t * h_t)
            db_h += dtanh.sum(axis=0)
            dW_hh += dtanh.T @ h_prev + L2 * W_hh
            dW_xh += dtanh.T @ x_t + L2 * W_xh
            # Embedding gradients (scatter add)
            for b in range(B):
                dE[x_t_idx[b]] += dtanh[b] @ W_xh
            dh_next = dtanh @ W_hh

        return loss, [dE, dW_xh, dW_hh, db_h, dW_hy, db_y]

    # Training loop
    idx_all = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(idx_all)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n, BATCH):
            batch_idx = idx_all[start:start + BATCH]
            x_batch = X[batch_idx]
            y_batch = y[batch_idx]
            loss, grads = loss_and_grad(x_batch, y_batch)
            epoch_loss += loss * len(batch_idx)
            batches += 1
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional: print progress
        # print(f"Epoch {epoch+1}: loss={epoch_loss/n:.4f}", file=sys.stderr)

    # Write weights
    out = bytearray()
    out += struct.pack("<5i", MAGIC, EMB_DIM, HIDDEN_DIM, vocab_size, context_len)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* RNN inference for tinyshakespeare next‑character prediction.
 * ./infer weights.bin in.rec N
 * Each input record: 16 raw bytes. Output: one byte class index. */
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

/* Hardcoded class_chars from the task card (order = class index). */
static const char *class_chars[] = {
    "\n", " ", "!", "$", "&", "'", ",", "-", ".", "3", ":", ";", "?",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"
};
static const int NUM_CLASSES = 65;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int emb_dim = hd[1], hidden_dim = hd[2], vocab = hd[3], context_len = hd[4];
    if (vocab != NUM_CLASSES || context_len != 16) { fprintf(stderr, "weights dim mismatch\n"); return 3; }

    /* Expected weight size: E[vocab,emb], W_xh[hid,emb], W_hh[hid,hid], b_h[hid], W_hy[vocab,hid], b_y[vocab] */
    size_t expected = 20
        + vocab * emb_dim * 4
        + hidden_dim * emb_dim * 4
        + hidden_dim * hidden_dim * 4
        + hidden_dim * 4
        + vocab * hidden_dim * 4
        + vocab * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wdata + 20);
    float *E = ptr; ptr += vocab * emb_dim;
    float *W_xh = ptr; ptr += hidden_dim * emb_dim;
    float *W_hh = ptr; ptr += hidden_dim * hidden_dim;
    float *b_h = ptr; ptr += hidden_dim;
    float *W_hy = ptr; ptr += vocab * hidden_dim;
    float *b_y = ptr;

    /* Build byte -> class index lookup (255 = invalid). */
    uint8_t byte_to_idx[256];
    memset(byte_to_idx, 255, 256);
    for (int i = 0; i < NUM_CLASSES; i++) {
        byte_to_idx[(unsigned char)class_chars[i][0]] = (uint8_t)i;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(hidden_dim * sizeof(float));
    float *logits = malloc(vocab * sizeof(float));
    float *x_emb = malloc(emb_dim * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, hidden_dim * sizeof(float));
        for (int step = 0; step < 16; step++) {
            uint8_t idx = byte_to_idx[xi[step]];
            if (idx == 255) { fprintf(stderr, "invalid byte %d at step %d\n", xi[step], step); return 3; }
            float *e = E + idx * emb_dim;
            /* h = tanh( x_emb @ W_xh^T + h @ W_hh^T + b_h ) */
            for (int j = 0; j < hidden_dim; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < emb_dim; k2++) sum += e[k2] * W_xh[j * emb_dim + k2];
                for (int k2 = 0; k2 < hidden_dim; k2++) sum += h[k2] * W_hh[j * hidden_dim + k2];
                h[j] = tanhf(sum);
            }
        }
        /* logits = h @ W_hy^T + b_y */
        for (int c = 0; c < vocab; c++) {
            float sum = b_y[c];
            for (int j = 0; j < hidden_dim; j++) sum += h[j] * W_hy[c * hidden_dim + j];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < vocab; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```