```hypothesis
The label-glu family uses per-position byte embeddings summed into a context vector, followed by a gated linear unit (GLU) layer and a final linear classifier. The GLU's multiplicative gating captures pairwise interactions between context positions more effectively than additive models, which is critical for character-level language modeling where specific byte combinations (e.g., "th", "ing") strongly predict the next character. Training uses Adam with L2 regularization on all weights, tuned on the last 20% of train.in. If dev accuracy does not exceed label-kn's 0.5157, the hypothesis fails.
```

```python
"""label-glu: per-position byte embeddings + gated linear unit (GLU) + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x474C5531, int32 d, D, H, C; float32 T1[d][256][H], T2[d][256][H], b1[H], b2[H], W3[H][C], b3[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
D = 64          # embedding dimension
H = 64          # GLU hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000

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
    E = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    b2 = np.zeros(H, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute number of epochs
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding sum: (B, D)
            x = np.zeros((B, D), np.float32)
            for j in range(d):
                x += E[j, xb[:, j], :]
            a = x @ W1 + b1                      # (B, H)
            g_pre = x @ W2 + b2
            g = 1.0 / (1.0 + np.exp(-g_pre))     # sigmoid
            h = a * g                            # (B, H)
            logits = h @ W3 + b3                 # (B, C)

            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradients
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backprop
            dW3 = h.T @ dlogits
            db3 = dlogits.sum(axis=0)

            dh = dlogits @ W3.T                  # (B, H)
            da = dh * g
            dg = dh * a
            dg_pre = dg * g * (1.0 - g)          # derivative of sigmoid

            dx1 = da @ W1.T                      # (B, D)
            dx2 = dg_pre @ W2.T                  # (B, D)
            dx = dx1 + dx2                       # (B, D)

            dW1 = x.T @ da
            db1 = da.sum(axis=0)
            dW2 = x.T @ dg_pre
            db2 = dg_pre.sum(axis=0)

            # Embedding gradients
            dE = np.zeros_like(E)
            for j in range(d):
                np.add.at(dE[j], xb[:, j], dx)

            grads = [dE, dW1, db1, dW2, db2, dW3, db3]

            # L2 regularization gradients
            grads[0] += L2 * E
            grads[1] += L2 * W1
            grads[3] += L2 * W2
            grads[5] += L2 * W3

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1.0 - 0.9 ** t)
                v_hat = v[i] / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Fold embeddings into lookup tables T1, T2 for fast inference
    # T1[j, b, :] = E[j, b, :] @ W1   (d, 256, H)
    # T2[j, b, :] = E[j, b, :] @ W2
    T1 = np.einsum('jdv,vh->jdh', E, W1).astype(np.float32)
    T2 = np.einsum('jdv,vh->jdh', E, W2).astype(np.float32)

    # Pack weights
    magic = 0x474C5531  # "GLU1"
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header
    out += T1.tobytes()
    out += T2.tobytes()
    out += b1.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-glu inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x474C5531, int32 d, D, H, C;
 * float32 T1[d][256][H], T2[d][256][H], b1[H], b2[H], W3[H][C], b3[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x474C5531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || H <= 0 || D <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * (2L * d * 256 * H + 2L * H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *T2 = T1 + (long)d * 256 * H;
    const float *b1 = T2 + (long)d * 256 * H;
    const float *b2 = b1 + H;
    const float *W3 = b2 + H;
    const float *b3 = W3 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H);
    float *acc2 = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int u = 0; u < H; u++) { acc1[u] = b1[u]; acc2[u] = b2[u]; }

        for (int j = 0; j < d; j++) {
            const float *t1 = T1 + ((long)j * 256 + xi[j]) * H;
            const float *t2 = T2 + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) {
                acc1[u] += t1[u];
                acc2[u] += t2[u];
            }
        }

        for (int u = 0; u < H; u++) {
            float g = 1.0f / (1.0f + expf(-acc2[u]));
            h[u] = acc1[u] * g;
        }

        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H; u++) sum += h[u] * W3[(long)u * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```