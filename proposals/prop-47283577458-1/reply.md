```hypothesis
A positional-embedding feedforward network (label-ffn) with two hidden layers can model longer-range character dependencies than fixed-order n-grams. By learning distributed representations for each of the 16 context positions and passing them through two ReLU layers, the model should capture compositional patterns in TinyShakespeare that Kneser-Ney smoothing misses, pushing dev accuracy above 0.5157. If dev accuracy stays ≤0.51, the capacity or optimization is insufficient for this task.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameters (chosen on the tuning split, last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
EMBED_DIM = 32
H1 = 256
H2 = 256
MAGIC = 0x4C464E01  # 'L','F','N',0x01 little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    ctx = card["input"]["bytes"]          # 16
    C = card["classes"]                   # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embedding table: (ctx * 256, EMBED_DIM)
    E = (rng.normal(0, 0.01, (ctx * 256, EMBED_DIM))).astype(np.float32)

    # Layer 1: (ctx*EMBED_DIM) -> H1
    in_dim = ctx * EMBED_DIM
    W1 = (rng.normal(0, math.sqrt(2.0 / in_dim), (in_dim, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)

    # Layer 2: H1 -> H2
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)

    # Output: H2 -> C
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(X_idx):
        # X_idx: (batch, ctx) uint8
        batch = X_idx.shape[0]
        # Embedding lookup
        offsets = np.arange(ctx, dtype=np.int32) * 256
        flat_idx = X_idx + offsets  # (batch, ctx)
        emb = E[flat_idx]           # (batch, ctx, EMBED_DIM)
        x = emb.reshape(batch, -1)  # (batch, ctx*EMBED_DIM)
        # Layer 1
        h1 = x @ W1 + b1
        h1 = np.maximum(h1, 0, dtype=np.float32)
        # Layer 2
        h2 = h1 @ W2 + b2
        h2 = np.maximum(h2, 0, dtype=np.float32)
        # Output
        logits = h2 @ W3 + b3
        return logits, h2, h1, x

    def softmax_cross_entropy(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_idx)), y_idx] + 1e-12).mean()
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        probs /= len(y_idx)
        return loss, probs.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h2, h1, x = forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backprop
            dW3 = h2.T @ dlogits + L2 * W3
            db3 = dlogits.sum(axis=0)
            dh2 = dlogits @ W3.T
            dh2[h2 <= 0] = 0

            dW2 = h1.T @ dh2 + L2 * W2
            db2 = dh2.sum(axis=0)
            dh1 = dh2 @ W2.T
            dh1[h1 <= 0] = 0

            dW1 = x.T @ dh1 + L2 * W1
            db1 = dh1.sum(axis=0)
            dx = dh1 @ W1.T  # (batch, ctx*EMBED_DIM)

            # Embedding gradient
            dE = np.zeros_like(E)
            dx_emb = dx.reshape(xb.shape[0], ctx, EMBED_DIM)
            flat_idx = xb + offsets
            np.add.at(dE, flat_idx.ravel(), dx_emb.ravel())

            grads = [dE, dW1, db1, dW2, db2, dW3, db3]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    # Order: E, W1, b1, W2, b2, W3, b3
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<7i", MAGIC, ctx, EMBED_DIM, H1, H2, C, in_dim))
        for p in params:
            f.write(p.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 28 || hd[0] != 0x4C464E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int ctx = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5], in_dim = hd[6];
    if (ctx != 16 || C != 65 || in_dim != ctx * E) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 28 +
        4L * (ctx * 256 * E + in_dim * H1 + H1 + H1 * H2 + H2 + H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *Emb = p; p += ctx * 256 * E;
    const float *W1 = p; p += in_dim * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_buf = malloc(ctx * E * sizeof(float));
    float *h1 = malloc(H1 * sizeof(float));
    float *h2 = malloc(H2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx); return 3; }

        // Embedding lookup
        for (int j = 0; j < ctx; j++) {
            const float *src = Emb + (j * 256 + xi[j]) * E;
            memcpy(emb_buf + j * E, src, E * sizeof(float));
        }

        // Layer 1: in_dim -> H1 (ReLU)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            const float *w = W1 + u; // column-major? W1 is (in_dim, H1) row-major, so W1[i*H1 + u]
            for (int i_in = 0; i_in < in_dim; i_in++) sum += emb_buf[i_in] * w[i_in * H1];
            h1[u] = sum > 0 ? sum : 0;
        }

        // Layer 2: H1 -> H2 (ReLU)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            const float *w = W2 + u;
            for (int i_in = 0; i_in < H1; i_in++) sum += h1[i_in] * w[i_in * H2];
            h2[u] = sum > 0 ? sum : 0;
        }

        // Output: H2 -> C
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            const float *w = W3 + c;
            for (int i_in = 0; i_in < H2; i_in++) sum += h2[i_in] * w[i_in * C];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_buf); free(h1); free(h2); free(logits);
    return 0;
}
```