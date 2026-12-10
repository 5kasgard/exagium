```hypothesis
A small recurrent neural network (RNN) with tanh activation processes the 16-byte context sequentially.
An embedding layer maps each byte to a 64-d vector, a recurrent layer updates a 64-d hidden state,
and a linear output layer predicts the next character (65 classes).
This captures sequential dependencies better than bag-of-positions models and can match Kneser-Ney
accuracy with lower inference cost due to fixed small hidden size.
If dev accuracy is below 0.45, the model capacity is insufficient for this task.
```

```python
"""RNN family for next-byte prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports embedding, recurrent, and output weights."""
import json, math, struct, sys

import numpy as np

SEED = 1
H = 64
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
VOCAB = 256
MAGIC = 0x524E4E01  # 'RNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def adam_step(param, grad, m, v, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    m *= beta1; m += (1 - beta1) * grad
    v *= beta2; v += (1 - beta2) * grad * grad
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    param -= lr * m_hat / (np.sqrt(v_hat) + eps)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    emb = rng.normal(0, 0.01, (VOCAB, H)).astype(np.float32)
    W_hh = rng.normal(0, 0.01, (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = rng.normal(0, 0.01, (H, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    # Adam states
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_Whh, v_Whh = np.zeros_like(W_hh), np.zeros_like(W_hh)
    m_bh, v_bh = np.zeros_like(b_h), np.zeros_like(b_h)
    m_Why, v_Why = np.zeros_like(W_hy), np.zeros_like(W_hy)
    m_by, v_by = np.zeros_like(b_y), np.zeros_like(b_y)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)
            h_seq = np.zeros((B, d, H), np.float32)
            for step in range(d):
                x_t = xb[:, step]
                emb_t = emb[x_t]
                h = np.tanh(emb_t + h @ W_hh + b_h)
                h_seq[:, step, :] = h

            logits = h @ W_hy + b_y
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Output layer gradients
            dW_hy = h.T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T

            # Backprop through time
            dW_hh = np.zeros((H, H), np.float32)
            db_h = np.zeros(H, np.float32)
            demb = np.zeros((VOCAB, H), np.float32)

            for step in reversed(range(d)):
                h_t = h_seq[:, step, :]
                h_prev = h_seq[:, step - 1, :] if step > 0 else np.zeros((B, H), np.float32)
                dtanh = dh * (1 - h_t * h_t)
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)
                x_t = xb[:, step]
                np.add.at(demb, x_t, dtanh)
                dh = dtanh @ W_hh.T

            # L2 regularization
            dW_hy += L2 * W_hy
            dW_hh += L2 * W_hh
            demb += L2 * emb

            t += 1
            adam_step(emb, demb, m_emb, v_emb, t)
            adam_step(W_hh, dW_hh, m_Whh, v_Whh, t)
            adam_step(b_h, db_h, m_bh, v_bh, t)
            adam_step(W_hy, dW_hy, m_Why, v_Why, t)
            adam_step(b_y, db_y, m_by, v_by, t)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* RNN inference: ./infer weights.bin in.rec N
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
    if (nw < 16 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0 || H > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (256L * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W_hh = emb + 256L * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *emb_t = emb + (long)xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = emb_t[j] + b_h[j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[(long)k2 * H + j];
                h[j] = tanhf(sum);
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(logits);
    return 0;
}
```