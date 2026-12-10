```hypothesis
A small recurrent neural network with shared weights across the 16‑byte context captures sequential dependencies better than n‑grams or position‑independent models, while staying parameter‑efficient and fast at inference. The model uses an embedding layer (256×32), a tanh RNN (hidden size 64), and a linear output layer (64→65). Trained with Adam on all 24 k examples, it should exceed the 0.5157 accuracy of label‑kn. If dev accuracy ≤ 0.5157, the approach fails.
```

```python
"""RNN family for next‑character prediction from 16‑byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x524E4E31, d=16, D=32, H=64, C=65; float32 arrays in order:
E[256*D], W_xh[D*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all data)
D = 32          # embedding dimension
H = 64          # hidden size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    ctx_len = card["input"]["bytes"]          # 16
    C = card["classes"]                       # 65
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Deterministic RNG
    rng = np.random.default_rng(SEED)

    # Xavier initialization
    scale_E = math.sqrt(3.0 / D)
    E = rng.uniform(-scale_E, scale_E, (256, D)).astype(np.float32)
    scale_xh = math.sqrt(6.0 / (D + H))
    W_xh = rng.uniform(-scale_xh, scale_xh, (D, H)).astype(np.float32)
    scale_hh = math.sqrt(6.0 / (H + H))
    W_hh = rng.uniform(-scale_hh, scale_hh, (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    scale_hy = math.sqrt(6.0 / (H + C))
    W_hy = rng.uniform(-scale_hy, scale_hy, (H, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [E, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # One‑hot targets for vectorized loss
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y_onehot[idx]   # (B, C)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)   # hidden state
            # Store intermediate h for BPTT
            h_seq = np.zeros((B, ctx_len, H), np.float32)
            for step in range(ctx_len):
                x_emb = E[xb[:, step]]                 # (B, D)
                pre = x_emb @ W_xh + h @ W_hh + b_h    # (B, H)
                h = np.tanh(pre)
                h_seq[:, step] = h
            logits = h @ W_hy + b_y                    # (B, C)
            # Softmax + cross‑entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            dlogits = (probs - yb) / B                 # (B, C)

            # Backward pass
            dW_hy = h.T @ dlogits + L2 * W_hy
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T                      # (B, H)

            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            dE = np.zeros_like(E)

            # BPTT through time steps
            for step in reversed(range(ctx_len)):
                h_prev = h_seq[:, step-1] if step > 0 else np.zeros((B, H), np.float32)
                h_now = h_seq[:, step]
                # tanh derivative
                dtanh = dh * (1.0 - h_now * h_now)     # (B, H)
                # Accumulate gradients
                x_emb = E[xb[:, step]]
                dW_xh += x_emb.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)
                # Gradient w.r.t embedding (scatter‑add)
                for b in range(B):
                    dE[xb[b, step]] += dtanh[b] @ W_xh.T
                # Propagate to previous hidden state
                dh = dtanh @ W_hh.T

            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh

            grads = [dE, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Gradient clipping (global norm)
            total_norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                grads = [g * scale for g in grads]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights file
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<5i", magic, ctx_len, D, H, C)
    # Order: E, W_xh, W_hh, b_h, W_hy, b_y
    body = b""
    for arr in params:
        body += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* RNN family inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x524E4E31, int32 d, D, H, C; then float32 arrays:
 * E[256*D], W_xh[D*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]. */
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
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L * (256L*D + (long)D*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256 * D;
    const float *W_xh = p; p += (long)D * H;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *e = E + xi[step] * D;
            // x_emb @ W_xh
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < D; k2++) sum += e[k2] * W_xh[k2 * H + j];
                tmp[j] = sum;
            }
            // h @ W_hh
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2 * H + j];
                tmp[j] += sum;
            }
            // tanh
            for (int j = 0; j < H; j++) h_new[j] = tanhf(tmp[j]);
            memcpy(h, h_new, H * sizeof(float));
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```