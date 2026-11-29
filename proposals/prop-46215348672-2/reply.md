```hypothesis
We propose "label-embed": a small neural network with learned byte embeddings (shared across positions) and positional embeddings, summed to form a dense context vector, followed by an optional ReLU hidden layer and a linear output layer. This captures cross-position interactions and character similarities that the linear one-hot model misses, while keeping inference fast (dense dot products). On tinyshakespeare, local character patterns are strong; embeddings should generalize better than 4096 sparse features. If dev accuracy ≤ 0.3375 (label-linear) or inference cost > 10k Ir/item, the hypothesis fails.
```

```python
"""label-embed: byte + positional embeddings -> optional ReLU MLP -> next char.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x454D4244, d, E, H, C; float32 arrays in order:
  byte_emb[256*E], pos_emb[d*E], (W1[E*H], b1[H], W2[H*C], b2[C]) if H>0 else (W_out[E*C], b_out[C])."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
E = 16          # embedding dimension
H = 64          # hidden layer size (0 for linear)
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x454D4244  # "EMBD"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    byte_emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    pos_emb  = (rng.normal(0, 0.01, (d, E))).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [byte_emb, pos_emb, W1, b1, W2, b2]
    else:
        W_out = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [byte_emb, pos_emb, W_out, b_out]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (m, d) uint8
        m = X_batch.shape[0]
        # context = sum_j (byte_emb[X[:,j]] + pos_emb[j])
        ctx = np.zeros((m, E), np.float32)
        for j in range(d):
            ctx += byte_emb[X_batch[:, j]] + pos_emb[j]
        if H:
            hidden = np.maximum(ctx @ W1 + b1, 0, dtype=np.float32)
            logits = hidden @ W2 + b2
            return ctx, hidden, logits
        else:
            logits = ctx @ W_out + b_out
            return ctx, None, logits

    def softmax_grad(logits, y_idx):
        # logits: (m, C), y_idx: (m,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            if H:
                ctx, hidden, logits = forward(Xb)
                g = softmax_grad(logits, yb)  # (m, C)
                # grads for W2, b2
                gW2 = hidden.T @ g + L2 * W2
                gb2 = g.sum(axis=0)
                # backprop to hidden
                gh = g @ W2.T
                gh[hidden <= 0] = 0.0
                # grads for W1, b1
                gW1 = ctx.T @ gh + L2 * W1
                gb1 = gh.sum(axis=0)
                # backprop to context
                gctx = gh @ W1.T
                # grads for byte_emb and pos_emb
                g_byte_emb = np.zeros_like(byte_emb)
                g_pos_emb = np.zeros_like(pos_emb)
                for j in range(d):
                    # gctx[:, :] added to byte_emb[Xb[:,j]] and pos_emb[j]
                    np.add.at(g_byte_emb, Xb[:, j], gctx)
                    g_pos_emb[j] += gctx.sum(axis=0)
                g_byte_emb += L2 * byte_emb
                g_pos_emb += L2 * pos_emb
                grads = [g_byte_emb, g_pos_emb, gW1, gb1, gW2, gb2]
            else:
                ctx, _, logits = forward(Xb)
                g = softmax_grad(logits, yb)
                gW_out = ctx.T @ g + L2 * W_out
                gb_out = g.sum(axis=0)
                gctx = g @ W_out.T
                g_byte_emb = np.zeros_like(byte_emb)
                g_pos_emb = np.zeros_like(pos_emb)
                for j in range(d):
                    np.add.at(g_byte_emb, Xb[:, j], gctx)
                    g_pos_emb[j] += gctx.sum(axis=0)
                g_byte_emb += L2 * byte_emb
                g_pos_emb += L2 * pos_emb
                grads = [g_byte_emb, g_pos_emb, gW_out, gb_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", MAGIC, d, E, H, C)
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    if H:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        out += W_out.astype("<f4").tobytes()
        out += b_out.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected weight size
    long expected = 20;
    expected += 256L * E;          // byte_emb
    expected += (long)d * E;       // pos_emb
    if (H) {
        expected += (long)E * H;   // W1
        expected += H;             // b1
        expected += (long)H * C;   // W2
        expected += C;             // b2
    } else {
        expected += (long)E * C;   // W_out
        expected += C;             // b_out
    }
    expected *= 4; // float32 bytes
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *byte_emb = (const float *)(hd + 5);
    const float *pos_emb  = byte_emb + 256L * E;
    const float *W1 = pos_emb + (long)d * E;
    const float *b1 = W1 + (H ? (long)E * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (long)H * C : 0);
    const float *W_out = W1; // same memory if H=0
    const float *b_out = b1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *ctx = (float *)malloc(sizeof(float) * E);
    float *hidden = H ? (float *)malloc(sizeof(float) * H) : NULL;
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // ctx = sum_j (byte_emb[xi[j]] + pos_emb[j])
        memset(ctx, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + (long)xi[j] * E;
            const float *pe = pos_emb + (long)j * E;
            for (int e = 0; e < E; e++) ctx[e] += be[e] + pe[e];
        }

        if (H) {
            // hidden = ReLU(ctx @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int e = 0; e < E; e++) sum += ctx[e] * W1[(long)e * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = ctx @ W_out + b_out
            for (int c = 0; c < C; c++) {
                float sum = b_out[c];
                for (int e = 0; e < E; e++) sum += ctx[e] * W_out[(long)e * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(ctx); free(hidden); free(logits);
    return 0;
}
```