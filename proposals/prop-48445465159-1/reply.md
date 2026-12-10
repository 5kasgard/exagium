```hypothesis
Family: label-embedmlp (shared byte embeddings + positional embeddings + 2-layer MLP).
Why: Character-level language modeling benefits from weight sharing across positions; embeddings capture similarity between characters, positional embeddings capture order. A small MLP on top can learn non-linear interactions. This should outperform fixed n-grams (label-kn) by generalizing to unseen contexts, and beat label-linear/mlp16 which lack weight sharing.
Failure: If dev accuracy <= 0.5157 (label-kn) or CPU cost per item exceeds label-kn's (unknown but likely low), the hypothesis is disproved.
```

```python
"""label-embedmlp: shared byte embeddings + positional embeddings + 2-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as:
magic 0x454D424C, int32 d D H C, float32 E[256*D], P[16*D], W1[D*H], b1[H], W2[H*C], b2[C]."""
import json, math, os, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
D = 64          # embedding dimension
H = 128         # hidden layer size
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 30
CLIP = 1.0      # gradient clipping

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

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
    E = (rng.normal(0, 1/math.sqrt(D), size=(256, D))).astype(np.float32)
    P = (rng.normal(0, 1/math.sqrt(D), size=(d, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0/D), size=(D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [E, P, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: (batch, d)
        # Embedding lookup and sum with positional embeddings
        emb = E[Xb] + P  # (batch, d, D)
        x = emb.sum(axis=1)  # (batch, D)
        h = x @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        logits = h @ W2 + b2
        return x, h, logits

    def loss_grad(logits, yb):
        # logits: (batch, C), yb: (batch,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        probs /= len(yb)
        return probs.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            x, h, logits = forward(Xb)
            g_logits = loss_grad(logits, yb)  # (batch, C)

            # Gradients
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0.0  # ReLU gradient
            g_W1 = x.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_x = g_h @ W1.T  # (batch, D)

            # Embedding gradients: g_x is sum over positions, so each position gets g_x
            g_E = np.zeros_like(E)
            g_P = np.zeros_like(P)
            for j in range(d):
                # Xb[:, j] are the byte values at position j
                np.add.at(g_E, Xb[:, j], g_x)
                g_P[j] += g_x.sum(axis=0)

            grads = [g_E, g_P, g_W1, g_b1, g_W2, g_b2]

            # Gradient clipping
            total_norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                grads = [g * scale for g in grads]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x454D424C  # "LBME" little-endian
    header = struct.pack("<5i", magic, d, D, H, C)
    blob = header
    for arr in [E, P, W1, b1, W2, b2]:
        blob += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x454D424C, int32 d D H C, float32 E[256*D], P[d*D], W1[D*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20 + 4L * (256L*D + (long)d*D + (long)D*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *P = E + 256L * D;
    const float *W1 = P + (long)d * D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * D);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // x_emb = sum_j (E[xi[j]] + P[j])
        memset(x_emb, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * D;
            const float *p = P + (long)j * D;
            for (int k = 0; k < D; k++) x_emb[k] += e[k] + p[k];
        }

        // h = ReLU(x_emb @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int k = 0; k < D; k++) sum += x_emb[k] * W1[(long)k * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }

    free(x_emb); free(h); free(logits);
    return 0;
}
```