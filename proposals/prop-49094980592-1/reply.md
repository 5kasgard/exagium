```hypothesis
We propose a character-level recurrent neural network with tied embeddings (family "label-rnn"). It shares a single embedding matrix across the 16 context positions and processes them sequentially with a tanh recurrent layer, then predicts the next character. This should capture sequential dependencies better than fixed-window feedforward models (label-linear, label-mlp16) and generalize better than n-grams due to distributed representations. If dev accuracy is ≤ 0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 64          # embedding dimension
H = 128         # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
MAGIC = 0x524E4E01  # 'RNN\x01' little-endian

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
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W_xh = (rng.normal(0, math.sqrt(2.0 / E), (E, H))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / H), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot for y
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y_onehot[idx]   # (B, C)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)
            hs = []              # store hidden states for backprop
            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B, E)
                h = np.tanh(x_emb @ W_xh + h @ W_hh + b_h)
                hs.append(h.copy())
            logits = h @ W_hy + b_y               # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = (probs - yb) / B            # (B, C)

            # Backward pass
            grads = [np.zeros_like(p) for p in params]
            # Output layer
            grads[4] = hs[-1].T @ dlogits + L2 * W_hy
            grads[5] = dlogits.sum(axis=0) + L2 * b_y
            dh_next = dlogits @ W_hy.T            # (B, H)

            # Recurrent layers backward through time
            for step in reversed(range(d)):
                h_t = hs[step]
                dh = dh_next * (1.0 - h_t * h_t)  # derivative of tanh
                if step > 0:
                    h_prev = hs[step - 1]
                else:
                    h_prev = np.zeros((B, H), np.float32)
                grads[2] += h_prev.T @ dh + L2 * W_hh
                grads[3] += dh.sum(axis=0) + L2 * b_h
                x_emb = emb[xb[:, step]]
                grads[1] += x_emb.T @ dh + L2 * W_xh
                # Embedding gradients: scatter-add
                d_emb = dh @ W_xh.T                # (B, E)
                np.add.at(grads[0], xb[:, step], d_emb)
                dh_next = dh @ W_hh.T

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Header: magic, E, H, C, d
    header = struct.pack("<5i", MAGIC, E, H, C, d)
    # All arrays in order: emb, W_xh, W_hh, b_h, W_hy, b_y
    body = b""
    for p in params:
        body += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (d != 16) { fprintf(stderr, "context length must be 16\n"); return 3; }
    if (C < 1 || C > 256 || E < 1 || H < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long total_floats = 256L * E + (long)E * H + (long)H * H + H + (long)H * C + C;
    if (nw != 20 + 4L * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_xh = emb + 256L * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *temp = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(float) * H);
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // temp = b_h
            memcpy(temp, b_h, sizeof(float) * H);
            // temp += e @ W_xh
            for (int ii = 0; ii < E; ii++) {
                float eval = e[ii];
                const float *w = W_xh + (long)ii * H;
                for (int jj = 0; jj < H; jj++) temp[jj] += eval * w[jj];
            }
            // temp += h @ W_hh
            for (int ii = 0; ii < H; ii++) {
                float hval = h[ii];
                const float *w = W_hh + (long)ii * H;
                for (int jj = 0; jj < H; jj++) temp[jj] += hval * w[jj];
            }
            // h = tanh(temp)
            for (int jj = 0; jj < H; jj++) h[jj] = tanhf(temp[jj]);
        }
        // logits = b_y + h @ W_hy
        memcpy(logits, b_y, sizeof(float) * C);
        for (int ii = 0; ii < H; ii++) {
            float hval = h[ii];
            const float *w = W_hy + (long)ii * C;
            for (int jj = 0; jj < C; jj++) logits[jj] += hval * w[jj];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```