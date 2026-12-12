```hypothesis
We propose a small Elman recurrent neural network (label-rnn) with shared embeddings and a single hidden layer. Unlike the existing MLP families that treat the 16-byte context as a bag of positions, the RNN processes bytes sequentially, which is a natural fit for character-level language modeling and can capture long-range dependencies within the fixed 16-byte window. With careful regularization (L2, early stopping on the tuning split) and Adam optimization, it should approach the performance of interpolated Kneser-Ney (0.5157) while maintaining low inference cost (O(16*H*(D+H+C)) per item). If the dev accuracy does not exceed 0.45, the hypothesis fails.
```

```python
"""label-rnn: Elman RNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embed(256->D), RNN(D->H, tanh), linear(H->C). Trained with BPTT, Adam, L2.
Weights format: magic 0x524E4E01, D, H, C, vocab=256; then float32 arrays in order:
emb[vocab*D], W_xh[D*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
D = 32          # embedding dimension
H = 64          # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100
VOCAB = 256

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16
    assert card["classes"] == 65
    C = card["classes"]
    seq_len = card["input"]["bytes"]

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, seq_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (VOCAB, D)) * math.sqrt(6.0 / (VOCAB + D))).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]  # Adam m, v

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, 16)
            y_batch = y[idx]          # (B,)
            B = len(idx)

            # Forward pass: store hidden states for BPTT
            h = np.zeros((B, H), np.float32)
            h_seq = np.zeros((seq_len, B, H), np.float32)
            for step in range(seq_len):
                x_t = x_batch[:, step]                 # (B,)
                e_t = emb[x_t]                         # (B, D)
                h = np.tanh(e_t @ W_xh + h @ W_hh + b_h)
                h_seq[step] = h

            # Output logits
            logits = h @ W_hy + b_y                    # (B, C)
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            probs /= B                                 # (B, C) gradient wrt logits

            # Backprop through output layer
            grad_W_hy = h.T @ probs + L2 * W_hy
            grad_b_y = probs.sum(axis=0)
            grad_h = probs @ W_hy.T                    # (B, H)

            # Backprop through time
            grad_W_xh = np.zeros_like(W_xh)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h = np.zeros_like(b_h)
            grad_emb = np.zeros_like(emb)
            dh_next = np.zeros((B, H), np.float32)

            for step in reversed(range(seq_len)):
                h_t = h_seq[step]
                dh = grad_h + dh_next
                dt = dh * (1.0 - h_t * h_t)            # derivative of tanh
                # gradients for this step
                grad_b_h += dt.sum(axis=0)
                if step > 0:
                    grad_W_hh += h_seq[step - 1].T @ dt
                    dh_next = dt @ W_hh.T
                else:
                    dh_next = np.zeros_like(dt)
                grad_W_xh += emb[x_batch[:, step]].T @ dt
                # embedding gradient: accumulate per token
                np.add.at(grad_emb, x_batch[:, step], dt @ W_xh.T)

            grad_W_xh += L2 * W_xh
            grad_W_hh += L2 * W_hh

            grads = [grad_emb, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x524E4E01
    header = struct.pack("<5i", magic, D, H, C, VOCAB)
    arrays = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: see train.py. C11, libc+libm only. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x524E4E01) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], VOCAB = hd[4];
    if (C != 65 || VOCAB != 256 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)VOCAB * D * 4 +
        (size_t)D * H * 4 +
        (size_t)H * H * 4 +
        (size_t)H * 4 +
        (size_t)H * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *W_xh = emb + VOCAB * D;
    const float *W_hh = W_xh + D * H;
    const float *b_h = W_hh + H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * H);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *e = emb + xi[step] * D;
            /* tmp = e @ W_xh + h @ W_hh + b_h */
            for (int j = 0; j < H; j++) tmp[j] = b_h[j];
            for (int d = 0; d < D; d++) {
                float ed = e[d];
                if (ed == 0.0f) continue;
                const float *w = W_xh + d * H;
                for (int j = 0; j < H; j++) tmp[j] += ed * w[j];
            }
            for (int u = 0; u < H; u++) {
                float hu = h[u];
                if (hu == 0.0f) continue;
                const float *w = W_hh + u * H;
                for (int j = 0; j < H; j++) tmp[j] += hu * w[j];
            }
            for (int j = 0; j < H; j++) h[j] = tanhf(tmp[j]);
        }

        /* logits = h @ W_hy + b_y */
        memcpy(logits, b_y, C * sizeof(float));
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            const float *w = W_hy + u * C;
            for (int c = 0; c < C; c++) logits[c] += hu * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(logits); free(tmp); free(wb); if (x) free(x);
    return 0;
}
```