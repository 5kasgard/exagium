```hypothesis
Family: label-embmlp (per-position byte embeddings + one ReLU hidden layer).
Reason: The 16-byte context has strong positional patterns; embeddings compress the 256-way categorical inputs into dense vectors, and a single hidden layer captures cross-position interactions that a linear model misses. The model stays small (E=8, H=64) for fast inference.
Failure signal: dev accuracy ≤ 0.35 (does not beat label-linear's 0.3375 by a meaningful margin).
```

```python
"""label-embmlp: per-position byte embeddings (E=8) + one ReLU hidden layer (H=64).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x454D424C, d, H, C, E
  float32 T[d][256][H]   # precomputed embedding@W1 per position/byte/hidden
  float32 b1[H]
  float32 W2[H][C]
  float32 b2[C]"""
import json, math, struct, sys

import numpy as np

E, H = 8, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> gradient dL/dlogits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1.0 / math.sqrt(E), size=(d, 256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    flat_sizes = [np.prod(s) for s in shapes]
    offsets = np.cumsum([0] + flat_sizes[:-1])

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward
            # Embedding lookup: (B, d, E)
            emb_seq = emb[:, xb.T].transpose(1, 0, 2)  # (B, d, E)
            flat = emb_seq.reshape(B, d * E)           # (B, d*E)
            hidden_pre = flat @ W1 + b1                # (B, H)
            hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
            logits = hidden @ W2 + b2                  # (B, C)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward
            g_W2 = hidden.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_hidden = g_logits @ W2.T
            g_hidden[hidden_pre <= 0] = 0.0  # ReLU grad
            g_W1 = flat.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(axis=0)
            g_flat = g_hidden @ W1.T         # (B, d*E)
            g_emb_seq = g_flat.reshape(B, d, E)  # (B, d, E)

            # Accumulate embedding gradients
            g_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(g_emb[j], xb[:, j], g_emb_seq[:, j])

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Precompute T[j][v][h] = sum_e emb[j][v][e] * W1[j*E+e][h]
    T = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        T[j] = emb[j] @ W1[j * E:(j + 1) * E]

    # Pack weights
    magic = 0x454D424C  # 'LMBE'
    header = struct.pack("<5i", magic, d, H, C, E)
    body = (
        T.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights layout (little-endian):
 *   int32 magic=0x454D424C, d, H, C, E
 *   float32 T[d][256][H]
 *   float32 b1[H]
 *   float32 W2[H][C]
 *   float32 b2[C] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (d != 16 || C != 65 || H <= 0 || E <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected_floats = (long)d * 256 * H + H + (long)H * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden_pre = malloc(sizeof(float) * H);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // hidden_pre = b1
        memcpy(hidden_pre, b1, H * sizeof(float));

        // Add T[j][xi[j]] for each position
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) hidden_pre[h] += t[h];
        }

        // ReLU
        for (int h = 0; h < H; h++) hidden[h] = hidden_pre[h] > 0.0f ? hidden_pre[h] : 0.0f;

        // scores = b2
        memcpy(scores, b2, C * sizeof(float));

        // scores += hidden * W2
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden_pre); free(hidden); free(scores);
    return 0;
}
```