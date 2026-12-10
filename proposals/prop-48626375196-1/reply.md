```hypothesis
We propose "label-rnn": a small Elman RNN with byte embeddings (embed=16, hidden=32). The 16-byte context is processed sequentially, capturing temporal dependencies better than fixed-window models. With ~10k parameters it fits the 24k training examples. If dev accuracy does not exceed label-kn's 0.5157, the family fails.
```

```python
"""label-rnn: Elman RNN with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
EMBED_DIM = 16
HIDDEN_SIZE = 32
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
CLIP = 5.0

MAGIC = 0x524E4E  # "RNN"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.1, (256, EMBED_DIM))).astype(np.float32)
    W_xh = (rng.normal(0, math.sqrt(2.0 / (EMBED_DIM + HIDDEN_SIZE)), (EMBED_DIM, HIDDEN_SIZE))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / (HIDDEN_SIZE + HIDDEN_SIZE)), (HIDDEN_SIZE, HIDDEN_SIZE))).astype(np.float32)
    b_h  = np.zeros(HIDDEN_SIZE, np.float32)
    W_hy = (rng.normal(0, math.sqrt(2.0 / (HIDDEN_SIZE + C)), (HIDDEN_SIZE, C))).astype(np.float32)
    b_y  = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            h = np.zeros((B, HIDDEN_SIZE), np.float32)
            hs = []              # store hidden states for BPTT
            for step in range(d):
                e = emb[xb[:, step]]                 # (B, E)
                h = np.tanh(e @ W_xh + h @ W_hh + b_h)
                hs.append(h.copy())
            logits = h @ W_hy + b_y                   # (B, C)
            probs = softmax(logits)

            # Loss gradient
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward
            grad_W_hy = hs[-1].T @ grad_logits
            grad_b_y  = grad_logits.sum(0)

            grad_h = grad_logits @ W_hy.T             # (B, H)

            grad_W_xh = np.zeros_like(W_xh)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h  = np.zeros_like(b_h)
            grad_emb  = np.zeros_like(emb)

            # BPTT
            for step in reversed(range(d)):
                h_t = hs[step]
                h_prev = hs[step-1] if step > 0 else np.zeros((B, HIDDEN_SIZE), np.float32)
                # tanh derivative
                grad_pre = grad_h * (1 - h_t * h_t)
                grad_W_xh += emb[xb[:, step]].T @ grad_pre
                grad_W_hh += h_prev.T @ grad_pre
                grad_b_h  += grad_pre.sum(0)
                grad_emb[xb[:, step]] += grad_pre @ W_xh.T
                grad_h = grad_pre @ W_hh.T

            # L2 regularization
            grad_W_xh += L2 * W_xh
            grad_W_hh += L2 * W_hh
            grad_W_hy += L2 * W_hy

            grads = [grad_emb, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]

            # Gradient clipping
            total_norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    out = struct.pack("<5i", MAGIC, d, EMBED_DIM, HIDDEN_SIZE, C)
    out += emb.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x524E4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)256 * E + (long)E * H + (long)H * H + H + (long)H * C + C;
    expected *= 4; /* float32 */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_xh = emb + 256 * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h  = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y  = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            float h_new[H];
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(logits);
    return 0;
}
```