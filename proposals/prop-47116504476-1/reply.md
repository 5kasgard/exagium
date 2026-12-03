```hypothesis
Family: embedding-mlp (shared byte embeddings + positional encodings + 1-hidden-layer MLP).
Why: Kneser-Ney n-grams excel at local statistics but cannot generalize across contexts. A shared embedding layer learns distributed character representations that capture semantic/syntactic similarity (e.g., vowels, punctuation), while positional encodings preserve order. A single ReLU layer on top models non-linear interactions. This architecture is far more parameter-efficient than per-position one-hot tables (label-linear/mlp16), enabling better generalization on 24k training examples.
Failure signal: dev accuracy ≤ 0.51 (does not beat label-kn's 0.5157) or inference cost > 2× label-linear.
```

```python
"""Embedding + MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: shared byte embedding (256×D) + positional encoding (16×D) → sum → ReLU(H) → 65 logits.
Exports: magic, d, D, H, C; embed[256][D], pos[16][D], W1[D][H], b1[H], W2[H][C], b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

D = 64          # embedding dimension
H = 128         # hidden units
SEED = 1
LR = 3e-3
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
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8)

    rng = np.random.default_rng(SEED)

    # Xavier init
    embed = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos = (rng.uniform(-1, 1, (d, D)) * math.sqrt(6.0 / d)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, pos, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)

            # forward: sum embeddings + positional
            # emb_sum[b] = sum_j embed[xb[b,j]] + pos[j]
            B = xb.shape[0]
            h = np.zeros((B, D), np.float32)
            for j in range(d):
                h += embed[xb[:, j]] + pos[j]

            # hidden layer
            a = h @ W1 + b1
            hid = np.maximum(a, 0)

            # output logits
            logits = hid @ W2 + b2

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # gradients
            g_W2 = hid.T @ probs + L2 * W2
            g_b2 = probs.sum(axis=0)
            g_hid = probs @ W2.T
            g_hid[a <= 0] = 0.0
            g_W1 = h.T @ g_hid + L2 * W1
            g_b1 = g_hid.sum(axis=0)

            # embedding gradients: scatter-add
            g_embed = np.zeros_like(embed)
            g_pos = np.zeros_like(pos)
            for j in range(d):
                np.add.at(g_embed, xb[:, j], g_hid)
                g_pos[j] += g_hid.sum(axis=0)

            grads = [g_embed, g_pos, g_W1, g_b1, g_W2, g_b2]

            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, D, H, C
    magic = 0x454D4C31  # 'EMB1' little-endian
    out = struct.pack("<5i", magic, d, D, H, C)
    out += embed.astype("<f4").tobytes()
    out += pos.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Embedding + MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D4C31, d, D, H, C
 *   float32 embed[256][D], pos[d][D], W1[D][H], b1[H], W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D <= 0 || H <= 0 || C != 65) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20L
        + 4L * 256 * D
        + 4L * d * D
        + 4L * D * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *pos_emb = embed + 256 * D;
    const float *W1 = pos_emb + d * D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *hid = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = sum_j embed[xi[j]] + pos_emb[j]
        memset(h, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * D;
            const float *p = pos_emb + (long)j * D;
            for (int m = 0; m < D; m++) h[m] += e[m] + p[m];
        }

        // hidden = ReLU(h @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + u;  // column-major? No, W1[D][H] row-major: W1[m*H + u]
            for (int m = 0; m < D; m++) sum += h[m] * w[m * H];
            hid[u] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hid @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hid[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```