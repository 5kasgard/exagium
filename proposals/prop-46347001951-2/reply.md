```hypothesis
The label-rnn family uses a small Elman RNN (hidden size 64) with shared byte embeddings to model sequential dependencies in the 16‑byte context. Unlike the linear baseline, it can capture patterns across positions (e.g., n‑gram statistics) which are crucial for character‑level language modeling. If dev accuracy does not exceed 0.3375 (label‑linear), the model capacity or training regimen is insufficient for this dataset.
```

```python
"""label-rnn: Elman RNN with shared embeddings for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
H = 64              # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SEQ_LEN = 16        # fixed by the task card
INPUT_DIM = 256     # byte values 0..255
OUTPUT_DIM = 65     # number of classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # Load training data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    n = len(X_bytes) // SEQ_LEN
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, SEQ_LEN)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    assert card["input"]["bytes"] == SEQ_LEN
    assert card["classes"] == OUTPUT_DIM

    rng = np.random.default_rng(SEED)

    # Xavier initialization for tanh
    def xavier_uniform(fan_in, fan_out):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)

    # Parameters
    embedding = xavier_uniform(INPUT_DIM, H)          # (256, H)
    W_hh = xavier_uniform(H, H)                       # (H, H)
    b_h = np.zeros(H, dtype=np.float32)               # (H,)
    W_hy = xavier_uniform(H, OUTPUT_DIM)              # (H, 65)
    b_y = np.zeros(OUTPUT_DIM, dtype=np.float32)      # (65,)

    params = [embedding, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-allocate arrays for forward/backward
    h_states = np.zeros((BATCH, SEQ_LEN, H), dtype=np.float32)
    pre_states = np.zeros((BATCH, SEQ_LEN, H), dtype=np.float32)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            if len(idx) < BATCH:
                # last batch might be smaller; pad with first indices (deterministic)
                pad = np.concatenate([idx, order[:BATCH - len(idx)]])
                idx = pad
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)

            # ----- Forward pass -----
            h = np.zeros((BATCH, H), dtype=np.float32)
            for step in range(SEQ_LEN):
                e = embedding[xb[:, step]]                # (B, H)
                pre = e + h @ W_hh.T + b_h                # (B, H)
                h = np.tanh(pre, dtype=np.float32)        # (B, H)
                h_states[:, step, :] = h
                pre_states[:, step, :] = pre
            scores = h @ W_hy + b_y                       # (B, 65)
            # Softmax + cross-entropy
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s, dtype=np.float32)
            sum_exp = exp_s.sum(axis=1, keepdims=True)
            log_probs = scores - max_s - np.log(sum_exp)
            loss = -log_probs[np.arange(BATCH), yb].mean()
            # L2 regularization
            l2_loss = 0.5 * L2 * (np.sum(embedding**2) + np.sum(W_hh**2) + np.sum(W_hy**2))
            loss += l2_loss

            # ----- Backward pass -----
            dscores = exp_s / sum_exp                     # (B, 65)
            dscores[np.arange(BATCH), yb] -= 1.0
            dscores /= BATCH                              # (B, 65)

            # Output layer gradients
            dW_hy = h_states[:, -1, :].T @ dscores        # (H, 65)
            db_y = dscores.sum(axis=0)                    # (65,)
            dh = dscores @ W_hy.T                         # (B, H)

            # Initialize parameter gradients
            dembedding = np.zeros_like(embedding)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)

            # Backprop through time
            for step in reversed(range(SEQ_LEN)):
                h_t = h_states[:, step, :]
                dtanh = dh * (1.0 - h_t * h_t)            # (B, H)
                # embedding gradient
                np.add.at(dembedding, xb[:, step], dtanh)
                # bias gradient
                db_h += dtanh.sum(axis=0)
                # recurrent weight gradient
                if step > 0:
                    h_prev = h_states[:, step - 1, :]
                    dW_hh += dtanh.T @ h_prev
                    dh = dtanh @ W_hh
                else:
                    dh = np.zeros_like(dh)  # no previous hidden state

            # Add L2 gradients
            dembedding += L2 * embedding
            dW_hh += L2 * W_hh
            dW_hy += L2 * W_hy

            grads = [dembedding, dW_hh, db_h, dW_hy, db_y]

            # ----- Adam update -----
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1.0 - 0.9 ** t)
                v_hat = v[i] / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Write weights.bin -----
    # Format: magic, INPUT_DIM, H, OUTPUT_DIM, SEQ_LEN, then flat float32 arrays in order:
    # embedding (256*H), W_hh (H*H), b_h (H), W_hy (H*65), b_y (65)
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<5i", magic, INPUT_DIM, H, OUTPUT_DIM, SEQ_LEN)
    arrays = [
        embedding.astype("<f4").tobytes(),
        W_hh.astype("<f4").tobytes(),
        b_h.astype("<f4").tobytes(),
        W_hy.astype("<f4").tobytes(),
        b_y.astype("<f4").tobytes(),
    ]
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        for arr in arrays:
            f.write(arr)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int input_dim = hd[1], H = hd[2], C = hd[3], seq_len = hd[4];
    if (input_dim != 256 || C != 65 || seq_len != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * ((long)input_dim * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embedding = (const float *)(hd + 5);
    const float *W_hh = embedding + (long)input_dim * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(H * sizeof(float));
    float *pre = (float *)malloc(H * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)seq_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, seq_len); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < seq_len; step++) {
            unsigned char byte = xi[step];
            const float *e = embedding + (long)byte * H;
            /* pre = e + h * W_hh^T + b_h */
            for (int j = 0; j < H; j++) pre[j] = e[j] + b_h[j];
            for (int j = 0; j < H; j++) {
                float hj = h[j];
                if (hj != 0.0f) {
                    const float *w = W_hh + (long)j * H;
                    for (int k = 0; k < H; k++) pre[k] += hj * w[k];
                }
            }
            for (int j = 0; j < H; j++) h[j] = tanhf(pre[j]);
        }
        /* scores = h * W_hy + b_y */
        memcpy(scores, b_y, C * sizeof(float));
        for (int j = 0; j < H; j++) {
            float hj = h[j];
            if (hj != 0.0f) {
                const float *w = W_hy + (long)j * C;
                for (int c = 0; c < C; c++) scores[c] += hj * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(pre); free(scores);
    return 0;
}
```