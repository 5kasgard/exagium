```hypothesis
The label-embmlp family uses token embeddings (256×E) plus positional embeddings (16×E) summed per position,
fed into a one-hidden-layer ReLU MLP (H units) and a linear output layer (65 classes).
This factorized input representation captures character–position interactions with far fewer parameters
than label-linear's one-hot encoding (16·256×65), while the hidden layer adds non-linear capacity.
We expect higher dev accuracy than label-linear (0.3375) at moderate CPU cost.
Failure: dev accuracy ≤ 0.3375 or instructions/item more than 2× label-linear.
```

```python
"""label-embmlp: token+position embeddings + one hidden ReLU layer for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding size
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]          # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    token_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb   = rng.normal(0, 0.01, (d, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = len(yb)

            # Forward
            # emb = token_emb[xb] + pos_emb  -> (B, d, E)
            emb = token_emb[xb] + pos_emb[None, :, :]
            flat = emb.reshape(B, d * E)               # (B, d*E)
            hidden_pre = flat @ W1 + b1                # (B, H)
            hidden = np.maximum(hidden_pre, 0)         # ReLU
            logits = hidden @ W2 + b2                  # (B, C)

            # Softmax + cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                        # (B, C)

            # Backprop
            dW2 = hidden.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dhidden = dlogits @ W2.T
            dhidden[hidden_pre <= 0] = 0.0             # ReLU grad
            dW1 = flat.T @ dhidden + L2 * W1
            db1 = dhidden.sum(axis=0)
            dflat = dhidden @ W1.T                     # (B, d*E)
            demb = dflat.reshape(B, d, E)              # (B, d, E)

            # Gradient for token_emb (scatter add)
            dtoken_emb = np.zeros_like(token_emb)
            for j in range(d):
                np.add.at(dtoken_emb, xb[:, j], demb[:, j, :])
            dtoken_emb += L2 * token_emb

            # Gradient for pos_emb (sum over batch)
            dpos_emb = demb.sum(axis=0) + L2 * pos_emb

            grads = [dtoken_emb, dpos_emb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x454D424D ('EMBM'), then d, E, H, C (int32)
    # Order: token_emb (256*E), pos_emb (d*E), W1 (d*E*H), b1 (H), W2 (H*C), b2 (C)
    header = struct.pack("<5i", 0x454D424D, d, E, H, C)
    blob = header
    blob += token_emb.astype("<f4").tobytes()
    blob += pos_emb.astype("<f4").tobytes()
    blob += W1.astype("<f4").tobytes()
    blob += b1.astype("<f4").tobytes()
    blob += W2.astype("<f4").tobytes()
    blob += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    /* Expected file size: header(20) + token_emb(256*E) + pos_emb(d*E)
       + W1(d*E*H) + b1(H) + W2(H*C) + b2(C) all float32 (4 bytes each) */
    long expected = 20 +
        4L * (256L * E + (long)d * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *token_emb = p; p += 256L * E;
    const float *pos_emb   = p; p += (long)d * E;
    const float *W1        = p; p += (long)d * E * H;
    const float *b1        = p; p += H;
    const float *W2        = p; p += (long)H * C;
    const float *b2        = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    if (!acc) { fprintf(stderr, "malloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* acc = b1 */
        for (int h = 0; h < H; h++) acc[h] = b1[h];

        /* For each position j, add (token_emb[byte] + pos_emb[j]) * W1_row */
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            const float *tok = token_emb + (long)byte * E;
            const float *posv = pos_emb + (long)j * E;
            for (int e = 0; e < E; e++) {
                float v = tok[e] + posv[e];
                const float *w1_row = W1 + ((long)j * E + e) * H;
                for (int h = 0; h < H; h++) acc[h] += v * w1_row[h];
            }
        }

        /* ReLU */
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;

        /* Output layer: find argmax of b2[c] + sum_h acc[h] * W2[h*C + c] */
        unsigned char best = 0;
        float best_score = -INFINITY;
        for (int c = 0; c < C; c++) {
            float score = b2[c];
            for (int h = 0; h < H; h++) score += acc[h] * W2[(long)h * C + c];
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```