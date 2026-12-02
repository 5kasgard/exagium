```hypothesis
Family: label-rnn — a small Elman RNN with shared byte embeddings (E=32, H=64) processing the 16-byte context sequentially. Character-level language modeling benefits from sequential processing and shared representations across positions, which n-grams and position-wise linear models cannot capture. If dev accuracy does not exceed 0.5157 (the label-kn baseline), the model is insufficient for this task.
```

```python
"""label-rnn: Elman RNN with shared byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 32          # embedding dimension
H = 64          # hidden size
LR = 0.01       # learning rate
MOMENTUM = 0.9  # momentum
BATCH = 64      # minibatch size
EPOCHS = 15     # training epochs
SEED = 1        # random seed
L2 = 1e-4       # L2 regularization

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65, "Unexpected card configuration"

    rng = np.random.default_rng(SEED)

    # Parameter initialization
    embedding = rng.normal(0, 1.0/math.sqrt(E), size=(256, E)).astype(np.float32)
    W_xh = rng.normal(0, math.sqrt(2.0/(E+H)), size=(E, H)).astype(np.float32)
    W_hh = rng.normal(0, math.sqrt(2.0/(H+H)), size=(H, H)).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_hy = rng.normal(0, math.sqrt(2.0/(H+C)), size=(H, C)).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    # Momentum velocities
    v_emb = np.zeros_like(embedding)
    v_W_xh = np.zeros_like(W_xh)
    v_W_hh = np.zeros_like(W_hh)
    v_b_h = np.zeros_like(b_h)
    v_W_hy = np.zeros_like(W_hy)
    v_b_y = np.zeros_like(b_y)

    n = X.shape[0]
    indices = np.arange(n)

    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            B = len(idx)
            batch_X = X[idx]   # (B, d)
            batch_y = y[idx]   # (B,)

            # Forward pass
            h = np.zeros((B, H), dtype=np.float32)
            h_list = [h.copy()]
            emb_list = []
            for t in range(d):
                emb = embedding[batch_X[:, t]]  # (B, E)
                emb_list.append(emb)
                h = np.tanh(emb @ W_xh + h @ W_hh + b_h)
                h_list.append(h.copy())

            logits = h @ W_hy + b_y  # (B, C)

            # Softmax and cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            dlogits = probs
            dlogits[np.arange(B), batch_y] -= 1.0
            dlogits /= B

            # Output layer gradients
            dW_hy = h_list[-1].T @ dlogits + L2 * W_hy
            db_y = np.sum(dlogits, axis=0)

            # Backprop through time
            dh_next = dlogits @ W_hy.T  # (B, H)
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(embedding)

            for t in reversed(range(d)):
                h_t = h_list[t+1]
                h_prev = h_list[t]
                emb_t = emb_list[t]
                dtanh = dh_next * (1.0 - h_t * h_t)  # (B, H)

                dW_xh += emb_t.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                db_h += np.sum(dtanh, axis=0)

                demb_batch = dtanh @ W_xh.T  # (B, E)
                np.add.at(demb, batch_X[:, t], demb_batch)

                dh_next = dtanh @ W_hh.T

            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh

            # Momentum updates
            v_emb = MOMENTUM * v_emb - LR * demb
            embedding += v_emb

            v_W_xh = MOMENTUM * v_W_xh - LR * dW_xh
            W_xh += v_W_xh

            v_W_hh = MOMENTUM * v_W_hh - LR * dW_hh
            W_hh += v_W_hh

            v_b_h = MOMENTUM * v_b_h - LR * db_h
            b_h += v_b_h

            v_W_hy = MOMENTUM * v_W_hy - LR * dW_hy
            W_hy += v_W_hy

            v_b_y = MOMENTUM * v_b_y - LR * db_y
            b_y += v_b_y

    # Write weights.bin
    magic = 0x524E4E01  # "RNN1"
    header = struct.pack("<5i", magic, d, E, H, C)
    out = bytearray(header)
    out += embedding.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Elman RNN with shared byte embeddings. Input record: 16 bytes. Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    long total_floats = 256L * E + E * H + H * H + H + H * C + C;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, 20 + 4 * total_floats); return 3; }

    const float *embedding = (const float *)(hd + 5);
    const float *W_xh = embedding + 256 * E;
    const float *W_hh = W_xh + E * H;
    const float *b_h = W_hh + H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(H * sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *tmp = (float *)malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));

        for (int t = 0; t < d; t++) {
            const float *emb = embedding + xi[t] * E;
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) sum += emb[e] * W_xh[e * H + j];
                tmp[j] = sum;
            }
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int u = 0; u < H; u++) sum += h[u] * W_hh[u * H + j];
                tmp[j] += sum;
            }
            for (int j = 0; j < H; j++) {
                h_new[j] = tanhf(tmp[j] + b_h[j]);
            }
            float *swap = h; h = h_new; h_new = swap;
        }

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = b_y[c];
            for (int u = 0; u < H; u++) score += h[u] * W_hy[u * C + c];
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```