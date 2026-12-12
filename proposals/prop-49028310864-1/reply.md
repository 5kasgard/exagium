```hypothesis
We propose label-rnn: a tiny recurrent network (embedding 16, hidden 32) unrolled over the 16-byte context.
RNNs share weights across time, capturing sequential patterns more efficiently than n-grams or fixed-window MLPs.
With ~8k parameters it should exceed Kneser-Ney's 0.5157 dev accuracy while staying fast (target < 20k Ir/item).
Failure: dev accuracy ≤ 0.5157 or Ir/item > 50k.
```

```python
"""label-rnn: small recurrent net for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split)
EMB = 16
HID = 32
SEED = 1
LR = 0.01
BATCH = 64
EPOCHS = 20
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(rng, V, E, H, C):
    # Embedding: V x E
    Emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / (V + E))).astype(np.float32)
    # RNN: W_xh (E x H), W_hh (H x H), b_h (H)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # Output: W_hy (H x C), b_y (C)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    return Emb, W_xh, W_hh, b_h, W_hy, b_y

def forward(params, X_batch):
    Emb, W_xh, W_hh, b_h, W_hy, b_y = params
    B, T = X_batch.shape
    H = W_xh.shape[1]
    # Embedding lookup: (B, T, E)
    X_emb = Emb[X_batch]  # (B, T, E)
    h = np.zeros((B, H), np.float32)
    h_seq = np.zeros((B, T, H), np.float32)
    for t in range(T):
        x_t = X_emb[:, t, :]  # (B, E)
        h = np.tanh(x_t @ W_xh + h @ W_hh + b_h)
        h_seq[:, t, :] = h
    logits = h @ W_hy + b_y  # (B, C)
    return logits, h_seq, X_emb

def loss_and_grad(params, X_batch, y_batch):
    Emb, W_xh, W_hh, b_h, W_hy, b_y = params
    B, T = X_batch.shape
    H = W_xh.shape[1]
    C = W_hy.shape[1]
    logits, h_seq, X_emb = forward(params, X_batch)
    # Softmax + cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
    # Gradient on logits
    dlogits = probs.copy()
    dlogits[np.arange(B), y_batch] -= 1.0
    dlogits /= B
    # Output layer gradients
    h_last = h_seq[:, -1, :]
    dW_hy = h_last.T @ dlogits + L2 * W_hy
    db_y = dlogits.sum(axis=0)
    dh_next = dlogits @ W_hy.T  # (B, H)
    # Backprop through time
    dW_xh = np.zeros_like(W_xh)
    dW_hh = np.zeros_like(W_hh)
    db_h = np.zeros_like(b_h)
    dEmb = np.zeros_like(Emb)
    dh = dh_next
    for t in reversed(range(T)):
        h_t = h_seq[:, t, :]
        h_prev = h_seq[:, t-1, :] if t > 0 else np.zeros((B, H), np.float32)
        x_t = X_emb[:, t, :]
        # tanh derivative
        dtanh = (1 - h_t * h_t) * dh
        # Gradients for this step
        dW_xh += x_t.T @ dtanh
        dW_hh += h_prev.T @ dtanh
        db_h += dtanh.sum(axis=0)
        # Embedding gradient
        dEmb[X_batch[:, t]] += dtanh @ W_xh.T
        # Propagate to previous step
        dh = dtanh @ W_hh.T
    # Add L2 to recurrent weights
    dW_xh += L2 * W_xh
    dW_hh += L2 * W_hh
    return loss, (dEmb, dW_xh, dW_hh, db_h, dW_hy, db_y)

def adam_step(params, grads, m, v, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = []
    new_m = []
    new_v = []
    for p, g, m_i, v_i in zip(params, grads, m, v):
        m_i = beta1 * m_i + (1 - beta1) * g
        v_i = beta2 * v_i + (1 - beta2) * (g * g)
        m_hat = m_i / (1 - beta1 ** t)
        v_hat = v_i / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_m.append(m_i)
        new_v.append(v_i)
    return new_params, new_m, new_v

def accuracy(params, X, y):
    logits, _, _ = forward(params, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    V = 256  # byte vocabulary
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning (if we were tuning), but we hardcode hyperparams.
    # Train on all data.
    rng = np.random.default_rng(SEED)
    params = init_params(rng, V, EMB, HID, C)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(params, Xb, yb)
            t += 1
            params, m, v = adam_step(params, grads, m, v, t)
    # Save weights
    Emb, W_xh, W_hh, b_h, W_hy, b_y = params
    # Magic: 0x524E4E01 ('RNN\1')
    magic = 0x524E4E01
    # Format: int32 magic, d, E, H, C; then float32 arrays in order:
    # Emb (V*E), W_xh (E*H), W_hh (H*H), b_h (H), W_hy (H*C), b_y (C)
    header = struct.pack("<5i", magic, d, EMB, HID, C)
    arrays = [Emb, W_xh, W_hh, b_h, W_hy, b_y]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index. */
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
    if (d != 16 || C != 65 || E != 16 || H != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L * (256L*E + E*H + H*H + H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *Emb = p; p += 256 * E;
    const float *W_xh = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *emb = Emb + xi[t] * E;
            // h = tanh(emb @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int e = 0; e < E; e++) sum += emb[e] * W_xh[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hh[hh * H + j];
                h[j] = tanhf(sum);
            }
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```