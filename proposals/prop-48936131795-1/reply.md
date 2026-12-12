```hypothesis
Family: label-rnn (simple Elman RNN with position-specific embeddings).
Why: Character-level language modeling benefits from sequential processing; a small RNN can capture dependencies beyond fixed n-grams while staying parameter-efficient. Position-specific embeddings preserve positional information. Training with BPTT on 16-step sequences is feasible in numpy and inference in C is a compact loop.
Failure signal: If dev accuracy stays below 0.45 or inference cost exceeds label-gbdt by >2x, the model is too weak or too heavy.
```

```python
"""label-rnn: Simple Elman RNN with per-position embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x524E4E31, d, E, H, C; float32 arrays in order:
  emb[d][256][E], W_xh[E][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 32          # embedding size
H = 128         # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # Xavier for recurrent weights
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward pass: store hidden states for BPTT
            h = np.zeros((B, H), np.float32)
            h_seq = np.zeros((d, B, H), np.float32)  # h_seq[t] = h after step t
            for step in range(d):
                # embedding lookup
                x_emb = emb[step, xb[:, step]]       # (B, E)
                # h = tanh(x_emb @ W_xh + h @ W_hh + b_h)
                pre = x_emb @ W_xh + h @ W_hh + b_h
                h = np.tanh(pre, dtype=np.float32)
                h_seq[step] = h

            # Output logits
            logits = h @ W_hy + b_y                  # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                               # dL/dlogits

            # Gradients for output layer
            dW_hy = h.T @ probs + L2 * W_hy
            db_y = probs.sum(axis=0)
            dh = probs @ W_hy.T                      # (B, H)

            # Backprop through time
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                h_t = h_seq[step]
                h_prev = h_seq[step-1] if step > 0 else np.zeros((B, H), np.float32)
                x_emb = emb[step, xb[:, step]]

                # dtanh = dh * (1 - h_t^2)
                dtanh = dh * (1.0 - h_t * h_t)
                # Gradients for W_xh, W_hh, b_h
                dW_xh += x_emb.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)
                # Gradient w.r.t. embedding input
                dx_emb = dtanh @ W_xh.T
                # Accumulate embedding gradients
                for b in range(B):
                    demb[step, xb[b, step]] += dx_emb[b]
                # Gradient for previous hidden state
                dh = dtanh @ W_hh.T

            # Add L2 to recurrent weights
            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh

            grads = [demb, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x524E4E31  # "RNN1"
    header = struct.pack("<5i", magic, d, E, H, C)
    # Flatten arrays in order: emb, W_xh, W_hh, b_h, W_hy, b_y
    arrays = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Simple Elman RNN with per-position embeddings. Input record = d bytes (d=16).
 * Output record = 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_xh = emb + (long)d * 256 * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + ((long)step * 256 + xi[step]) * E;
            // x_emb = e
            memcpy(x_emb, e, E * sizeof(float));
            // h_new = tanh(x_emb @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xh[(long)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[(long)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```