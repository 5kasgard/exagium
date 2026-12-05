```hypothesis
We propose label-rnn: a simple recurrent neural network with an embedding layer, tanh recurrence, and a linear output. RNNs naturally model sequential dependencies in the 16-byte context, and the embedding layer learns distributed character representations that generalize better than fixed n-grams. With hidden size 64 and embedding size 32, the model has ~50k parameters, enough to capture patterns in tinyshakespeare while remaining fast at inference (O(16*H^2) operations). If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline), the family fails.
```

```python
"""label-rnn: simple RNN with embedding for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
E = 32          # embedding dimension
H = 64          # hidden size
LR = 1e-3
BATCH = 64
EPOCHS = 10
L2 = 1e-5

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    W_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    W_xh  = rng.normal(0, 0.01, (E, H)).astype(np.float32)
    W_hh  = rng.normal(0, 0.01, (H, H)).astype(np.float32)
    b_h   = np.zeros(H, dtype=np.float32)
    W_hy  = rng.normal(0, 0.01, (H, C)).astype(np.float32)
    b_y   = np.zeros(C, dtype=np.float32)

    params = [W_emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot indices for embedding lookup (just use byte values directly)
    # We'll do embedding lookup by indexing W_emb.

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, 16)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), dtype=np.float32)
            # Store intermediate h for BPTT
            h_seq = np.zeros((B, 16, H), dtype=np.float32)
            e_seq = np.zeros((B, 16, E), dtype=np.float32)
            for step in range(16):
                e = W_emb[xb[:, step]]          # (B, E)
                e_seq[:, step] = e
                h = np.tanh(e @ W_xh + h @ W_hh + b_h)
                h_seq[:, step] = h

            logits = h @ W_hy + b_y              # (B, C)
            # Softmax
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            # Loss and gradient on logits
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Gradients for output layer
            dW_hy = h.T @ dlogits
            db_y = np.sum(dlogits, axis=0)

            # Backprop through time
            dh = dlogits @ W_hy.T                # (B, H)
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            dW_emb = np.zeros_like(W_emb)

            for step in reversed(range(16)):
                h_t = h_seq[:, step]
                dh_raw = dh * (1.0 - h_t * h_t)   # derivative of tanh
                db_h += np.sum(dh_raw, axis=0)
                dW_xh += e_seq[:, step].T @ dh_raw
                if step > 0:
                    dW_hh += h_seq[:, step-1].T @ dh_raw
                else:
                    # h_0 is zero, no gradient to W_hh from initial state
                    pass
                # Embedding gradient
                # dh_raw @ W_xh.T gives (B, E), add to dW_emb at indices xb[:, step]
                dW_emb[xb[:, step]] += dh_raw @ W_xh.T
                # Propagate dh to previous step
                dh = dh_raw @ W_hh.T

            # Add L2 regularization gradients
            dW_emb += L2 * W_emb
            dW_xh  += L2 * W_xh
            dW_hh  += L2 * W_hh
            dW_hy  += L2 * W_hy

            grads = [dW_emb, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights for inference
    # Magic: 0x524E4E01 ("RNN\1")
    # Format: int32 magic, d, E, H, C; then float32 arrays in order:
    # W_emb (256*E), W_xh (E*H), W_hh (H*H), b_h (H), W_hy (H*C), b_y (C)
    header = struct.pack("<5i", 0x524E4E01, d, E, H, C)
    arrays = [W_emb, W_xh, W_hh, b_h, W_hy, b_y]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * (256L*E + (long)E*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_emb = p; p += 256 * E;
    const float *W_xh  = p; p += E * H;
    const float *W_hh  = p; p += H * H;
    const float *b_h   = p; p += H;
    const float *W_hy  = p; p += H * C;
    const float *b_y   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(H * sizeof(float));
    float *e = (float *)malloc(E * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    float *probs = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *emb_row = W_emb + byte * E;
            // e = W_emb[byte]
            memcpy(e, emb_row, E * sizeof(float));
            // h = tanh(e @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_xh[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[k * H + j];
                h[j] = tanhf(sum);
            }
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        // softmax + argmax
        float max_logit = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > max_logit) max_logit = logits[c];
        float sum_exp = 0.0f;
        for (int c = 0; c < C; c++) {
            probs[c] = expf(logits[c] - max_logit);
            sum_exp += probs[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (probs[c] > probs[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```