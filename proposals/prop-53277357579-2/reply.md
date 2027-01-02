```hypothesis
We propose "label-embed-mlp": a neural network that embeds each of the 16 context bytes into a 16-dimensional vector, concatenates them (256-d), passes through a 128-unit ReLU hidden layer, and predicts the next character with a linear layer. Learned embeddings capture byte similarities, and the hidden layer models non-linear context interactions, which should outperform Kneser-Ney's fixed n-gram statistics on this character-level task. If dev accuracy does not exceed 0.5157, it suggests the model cannot sufficiently generalize from 24k samples or the architecture lacks appropriate inductive bias for language modeling.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 16          # embedding dimension
H = 128         # hidden units
LR = 1e-3       # learning rate
L2 = 1e-4       # L2 regularization
BATCH = 64
EPOCHS = 80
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

    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d).astype(np.int64)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    scale_emb = math.sqrt(3.0 / 256)
    embed = (rng.uniform(-scale_emb, scale_emb, (256, E))).astype(np.float32)

    in_dim = d * E
    scale1 = math.sqrt(6.0 / (in_dim + H))
    W1 = (rng.uniform(-scale1, scale1, (in_dim, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)

    scale2 = math.sqrt(6.0 / (H + C))
    W2 = (rng.uniform(-scale2, scale2, (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p, np.float32), np.zeros_like(p, np.float32)) for p in params]

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def relu(x):
        return np.maximum(x, 0, dtype=np.float32)

    def forward(X_batch):
        # X_batch: (B, d) int64
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        emb_seq = embed[X_batch]               # (B, d, E)
        flat = emb_seq.reshape(B, in_dim)       # (B, in_dim)
        hidden_pre = flat @ W1 + b1             # (B, H)
        hidden = relu(hidden_pre)               # (B, H)
        logits = hidden @ W2 + b2               # (B, C)
        return logits, hidden, hidden_pre, flat, emb_seq

    def loss_and_grad(logits, y_batch, hidden, hidden_pre, flat, emb_seq):
        B = logits.shape[0]
        # Softmax + cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        dlogits = probs / B                     # (B, C)

        # Output layer gradients
        dW2 = hidden.T @ dlogits                # (H, C)
        db2 = dlogits.sum(axis=0)               # (C,)
        dhidden = dlogits @ W2.T                # (B, H)

        # ReLU gradient
        dhidden_pre = dhidden * (hidden_pre > 0)  # (B, H)

        # Hidden layer gradients
        dW1 = flat.T @ dhidden_pre              # (in_dim, H)
        db1 = dhidden_pre.sum(axis=0)           # (H,)
        dflat = dhidden_pre @ W1.T              # (B, in_dim)

        # Embedding gradients
        demb_seq = dflat.reshape(B, d, E)       # (B, d, E)
        dembed = np.zeros_like(embed)           # (256, E)
        for j in range(d):
            idx = X_batch[:, j]                 # (B,)
            np.add.at(dembed, idx, demb_seq[:, j, :])

        return [dembed, dW1, db1, dW2, db2]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, hidden, hidden_pre, flat, emb_seq = forward(X_batch)
            grads = loss_and_grad(logits, y_batch, hidden, hidden_pre, flat, emb_seq)

            # Add L2 regularization to weight gradients (not biases)
            grads[1] += L2 * W1
            grads[3] += L2 * W2

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Format: magic, d, E, H, C (int32), then float32 arrays in order:
    # embed (256*E), W1 (in_dim*H), b1 (H), W2 (H*C), b2 (C)
    magic = 0x454D424D  # "MBM E" little-endian? Just a unique number.
    out = struct.pack("<5i", magic, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    int in_dim = d * E;
    long expected = 20L + 4L * (256L*E + in_dim*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + 256L * E;
    const float *b1 = W1 + in_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *flat = malloc(sizeof(float) * in_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(flat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < in_dim; m++) sum += flat[m] * W1[(long)m * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat); free(hidden); free(logits);
    return 0;
}
```