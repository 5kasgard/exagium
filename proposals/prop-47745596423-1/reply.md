```hypothesis
We propose "label-rnn", a small recurrent neural network with shared byte embeddings. The 16-byte context is processed sequentially by a tanh RNN (hidden size 64, embedding dim 32), then a linear layer predicts the next character. RNNs capture sequential dependencies better than n-grams or fixed-window MLPs, and with few parameters they can generalize well on this small dataset. If dev accuracy does not exceed 0.5157, the model lacks capacity or the RNN cannot capture long-range dependencies beyond 16 bytes.
```

```python
"""label-rnn: character-level RNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (would be tuned on the last 20% of train.in)
E = 32          # embedding dimension
H = 64          # hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 20
SEED = 1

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

    # Parameter initialization
    embed = (rng.uniform(-0.1, 0.1, (256, E))).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), dtype=np.float32)
            a_vals = []          # store pre-activations for backprop
            e_vals = []          # store embeddings for backprop
            for t_step in range(d):
                x_t = xb[:, t_step]                 # (B,)
                e_t = embed[x_t]                    # (B, E)
                e_vals.append(e_t)
                a_t = e_t @ W_xh + h @ W_hh + b_h   # (B, H)
                a_vals.append(a_t)
                h = np.tanh(a_t)
            logits = h @ W_hy + b_y                 # (B, C)

            # Softmax cross-entropy loss and gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                     # (B, C)

            # Gradients for output layer
            grad_W_hy = h.T @ dlogits + 2 * L2 * W_hy
            grad_b_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T                   # (B, H)

            # Backprop through time
            grad_W_xh = np.zeros_like(W_xh)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h = np.zeros_like(b_h)
            grad_embed = np.zeros_like(embed)

            for t_step in reversed(range(d)):
                a_t = a_vals[t_step]
                e_t = e_vals[t_step]
                h_prev = np.zeros((B, H), dtype=np.float32) if t_step == 0 else np.tanh(a_vals[t_step - 1])

                da = dh * (1.0 - np.tanh(a_t) ** 2)  # (B, H)

                grad_W_xh += e_t.T @ da + 2 * L2 * W_xh
                grad_W_hh += h_prev.T @ da + 2 * L2 * W_hh
                grad_b_h += da.sum(axis=0)

                dh = da @ W_hh.T                     # (B, H) for next step
                de = da @ W_xh.T                     # (B, E)

                # Accumulate embedding gradients
                np.add.at(grad_embed, xb[:, t_step], de)

            grads = [grad_embed, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, d, E, H, C, then embed[256][E], W_xh[E][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]
    magic = 0x524E4E52  # 'RNNR'
    total_floats = 256 * E + E * H + H * H + H + H * C + C
    expected_size = 4 * 5 + 4 * total_floats  # 5 int32 + floats
    out = struct.pack("<5i", magic, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    if len(out) != expected_size:
        raise RuntimeError(f"Weight size mismatch: {len(out)} vs {expected_size}")
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte class index (0..64). */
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
    if (nw < 20 || hd[0] != 0x524E4E52) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long total_floats = 256L * E + (long)E * H + (long)H * H + H + (long)H * C + C;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * E;
    const float *W_xh = p; p += (long)E * H;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *a = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *e_t = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            unsigned char byte = xi[t];
            const float *emb_row = embed + byte * E;
            memcpy(e_t, emb_row, E * sizeof(float));

            // a = e_t @ W_xh + h @ W_hh + b_h
            for (int j = 0; j < H; j++) a[j] = b_h[j];
            for (int u = 0; u < E; u++) {
                float eu = e_t[u];
                if (eu != 0.0f) {
                    const float *w = W_xh + (long)u * H;
                    for (int j = 0; j < H; j++) a[j] += eu * w[j];
                }
            }
            for (int u = 0; u < H; u++) {
                float hu = h[u];
                if (hu != 0.0f) {
                    const float *w = W_hh + (long)u * H;
                    for (int j = 0; j < H; j++) a[j] += hu * w[j];
                }
            }
            for (int j = 0; j < H; j++) h[j] = tanhf(a[j]);
        }

        // logits = h @ W_hy + b_y
        memcpy(logits, b_y, C * sizeof(float));
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu != 0.0f) {
                const float *w = W_hy + (long)u * C;
                for (int c = 0; c < C; c++) logits[c] += hu * w[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(a); free(logits); free(e_t);
    return 0;
}
```