```hypothesis
Family: label-rnn (Elman RNN with shared embeddings). A small recurrent network processes the 16-byte context sequentially, sharing parameters across positions. This captures sequential dependencies more naturally than position-wise feedforward models and should outperform n-gram smoothing on character-level language modeling. If dev accuracy does not exceed 0.5157, the model may be too small or the training data insufficient for the RNN to learn better than Kneser-Ney backoff.
```

```python
"""label-rnn: Elman RNN with shared embeddings for next-character prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib+numpy only.
Exports weights as: magic(0x524E4E), E,H,C,seq_len; then float32 arrays
emb[256*E], W_xh[E*H], W_hh[H*H], b_h[H], W_ho[H*C], b_o[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 64          # embedding dimension
H = 128         # hidden dimension
LR = 1e-3       # learning rate
L2 = 1e-5       # L2 regularization
BATCH = 64
EPOCHS = 50
SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets):
    """Return gradient of cross-entropy loss w.r.t logits (batch, C)."""
    batch = logits.shape[0]
    # stable softmax
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), targets] -= 1.0
    return probs / batch

def main():
    card = json.load(open(sys.argv[1]))
    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    seq_len = card["input"]["bytes"]
    C = card["classes"]
    # X_bytes is flat array of bytes, each record is seq_len bytes
    n = len(X_bytes) // seq_len
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, seq_len)
    y = np.frombuffer(y_bytes, dtype=np.uint8)  # each record is one byte class index
    assert y.shape[0] == n

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_ho = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_o = np.zeros(C, dtype=np.float32)

    params = [emb, W_xh, W_hh, b_h, W_ho, b_o]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (batch, seq_len)
            y_batch = y[idx]          # (batch,)
            batch_size = x_batch.shape[0]

            # Forward pass: store h at each step for BPTT
            h_seq = np.zeros((batch_size, seq_len, H), dtype=np.float32)
            h = np.zeros((batch_size, H), dtype=np.float32)
            for step in range(seq_len):
                x_t = emb[x_batch[:, step]]          # (batch, E)
                a = x_t @ W_xh + h @ W_hh + b_h      # (batch, H)
                h = np.tanh(a, dtype=np.float32)
                h_seq[:, step] = h

            logits = h @ W_ho + b_o                  # (batch, C)
            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, y_batch)  # (batch, C)

            # Backward pass
            dW_ho = h.T @ dlogits
            db_o = dlogits.sum(axis=0)
            dh = dlogits @ W_ho.T                    # (batch, H)

            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            dh_next = dh
            for step in reversed(range(seq_len)):
                h_t = h_seq[:, step]
                h_prev = h_seq[:, step-1] if step > 0 else np.zeros((batch_size, H), dtype=np.float32)
                x_t_indices = x_batch[:, step]       # (batch,)
                x_t = emb[x_t_indices]               # (batch, E)
                # tanh derivative
                dtanh = (1.0 - h_t * h_t) * dh_next  # (batch, H)
                db_h += dtanh.sum(axis=0)
                dW_xh += x_t.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                # gradient for embeddings: accumulate per index
                # Use np.add.at for unsorted segment sum
                np.add.at(demb, x_t_indices, dtanh @ W_xh.T)
                dh_next = dtanh @ W_hh.T

            # Average gradients over batch
            grads = [demb / batch_size,
                     dW_xh / batch_size,
                     dW_hh / batch_size,
                     db_h / batch_size,
                     dW_ho / batch_size,
                     db_o / batch_size]

            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x524E4E  # 'RNN'
    header = struct.pack("<5i", magic, E, H, C, seq_len)
    # Flatten all arrays in order
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_ho.astype("<f4").tobytes()
    out += b_o.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x524E4E), int32 E,H,C,seq_len; then float32 arrays
 * emb[256*E], W_xh[E*H], W_hh[H*H], b_h[H], W_ho[H*C], b_o[C]. */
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
    if (nw < 20 || hd[0] != 0x524E4E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], seq_len = hd[4];
    if (E <= 0 || H <= 0 || C <= 0 || C > 256 || seq_len != 16) {
        fprintf(stderr, "bad dimensions\n"); return 3; }
    /* Expected weight size: 20 + 4*(256*E + E*H + H*H + H + H*C + C) */
    long expected = 20L + 4L * (256L*E + (long)E*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256L * E;
    const float *W_xh = p; p += (long)E * H;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_ho = p; p += (long)H * C;
    const float *b_o = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    float *x_emb = (float *)malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)seq_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, seq_len); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < seq_len; step++) {
            unsigned char byte = xi[step];
            const float *e = emb + (long)byte * E;
            /* x_emb = e (already float) */
            /* h_new = tanh( x_emb @ W_xh + h @ W_hh + b_h ) */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xh[(long)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[(long)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            /* swap */
            float *tmp = h; h = h_new; h_new = tmp;
        }
        /* logits = h @ W_ho + b_o */
        for (int c = 0; c < C; c++) {
            float sum = b_o[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_ho[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```