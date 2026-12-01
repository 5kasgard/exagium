```hypothesis
Propose label-embmlp: per-position byte embeddings (16×256×E) followed by one ReLU hidden layer (H) and a linear output layer (C=65). Embeddings reduce the 4096-d one-hot input to 16×E (E=64), allowing a larger hidden layer (H=128) for similar compute. This captures character similarities and positional interactions better than linear models. If dev accuracy ≤ 0.34, the hypothesis fails.
```

```python
"""label-embmlp: embeddings + one ReLU layer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x454D4231, d, E, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, chosen a priori)
E = 64          # embedding size per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: [d, 256, E]
    emb = (rng.normal(0, 1/math.sqrt(E), size=(d, 256, E))).astype(np.float32)
    # W1: [d*E, H]
    W1 = (rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: [H, C]
    W2 = (rng.normal(0, math.sqrt(2.0/H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam states: m, v for each param
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # Forward
            # Embedding lookup: [B, d, E]
            x_emb = emb[:, xb, :]  # [d, B, E] -> transpose to [B, d, E]
            x_emb = np.transpose(x_emb, (1, 0, 2))
            x_flat = x_emb.reshape(B, d*E)  # [B, d*E]

            h_pre = x_flat @ W1 + b1        # [B, H]
            h = np.maximum(h_pre, 0)        # ReLU
            logits = h @ W2 + b2             # [B, C]

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B               # [B, C]

            # Backward
            dW2 = h.T @ dlogits + L2 * W2     # [H, C]
            db2 = dlogits.sum(axis=0)         # [C]

            dh = dlogits @ W2.T               # [B, H]
            dh_pre = dh * (h_pre > 0)         # [B, H]

            dW1 = x_flat.T @ dh_pre + L2 * W1 # [d*E, H]
            db1 = dh_pre.sum(axis=0)          # [H]

            dx_flat = dh_pre @ W1.T           # [B, d*E]
            dx_emb = dx_flat.reshape(B, d, E) # [B, d, E]

            # Gradient for embeddings: scatter-add over batch and positions
            demb = np.zeros_like(emb)
            # dx_emb is [B, d, E]; xb is [B, d]
            for b in range(B):
                for j in range(d):
                    demb[j, xb[b, j], :] += dx_emb[b, j, :]
            demb += L2 * emb

            grads = [demb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = states[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Precompute T[pos][byte][h] = sum_e emb[pos][byte][e] * W1[pos*E + e, h]
    T = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        T[j] = emb[j] @ W1[j*E:(j+1)*E, :]

    # Write weights
    magic = 0x454D4231  # "EMB1"
    out = struct.pack("<5i", magic, d, E, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic 0x454D4231, d, E, H, C (int32 each),
 *   T[d][256][H] float32, b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_pre = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    if (!h_pre || !scores) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h_pre = b1
        memcpy(h_pre, b1, H * sizeof(float));
        // Add T[pos][byte] for each position
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) h_pre[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (h_pre[h] < 0.0f) h_pre[h] = 0.0f;
        // scores = b2
        memcpy(scores, b2, C * sizeof(float));
        // scores += h_pre @ W2
        for (int h = 0; h < H; h++) {
            float hv = h_pre[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```