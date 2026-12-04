```hypothesis
Family: label-concatmlp – a feedforward neural language model that concatenates per-position embeddings (shared byte embeddings + learned positional embeddings) into a 1024-d vector, then passes through two ReLU hidden layers (128, 64) to 65 logits. This captures positional n-gram statistics without the parameter explosion of per-position tables, and the depth/width should surpass Kneser-Ney (0.5157) on this 16-byte context task. Failure: dev accuracy ≤ 0.51 or inference > 2× label-linear cost.
```
```python
"""label-concatmlp: shared byte embeddings + positional embeddings, concatenated, two hidden ReLU layers.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters (chosen on tuning split, then trained on all train)
D = 64          # embedding dimension
H1 = 128        # first hidden layer
H2 = 64         # second hidden layer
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Shared byte embeddings: 256 x D
    E_byte = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Positional embeddings: d x D
    E_pos = (rng.uniform(-1, 1, (d, D)) * math.sqrt(6.0 / d)).astype(np.float32)
    # First layer: (d*D) -> H1
    W1 = (rng.uniform(-1, 1, (d * D, H1)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # Second layer: H1 -> H2
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # Output layer: H2 -> C
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [E_byte, E_pos, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embeddings: (B, d, D)
        emb = E_byte[X_batch] + E_pos[np.newaxis, :, :]   # broadcasting
        # Concatenate: (B, d*D)
        concat = emb.reshape(B, d * D)
        # Layer 1
        h1 = concat @ W1 + b1
        h1 = np.maximum(h1, 0, dtype=np.float32)
        # Layer 2
        h2 = h1 @ W2 + b2
        h2 = np.maximum(h2, 0, dtype=np.float32)
        # Output
        logits = h2 @ W3 + b3
        return logits, concat, h1, h2

    def softmax_grad(logits, y_batch):
        # logits: (B, C), y_batch: (B,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return probs.astype(np.float32) / len(y_batch)

    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, concat, h1, h2 = forward(Xb)
            g_out = softmax_grad(logits, yb)                     # (B, C)

            # Gradients
            grad_W3 = h2.T @ g_out + L2 * W3
            grad_b3 = g_out.sum(axis=0)
            g_h2 = (g_out @ W3.T) * (h2 > 0)
            grad_W2 = h1.T @ g_h2 + L2 * W2
            grad_b2 = g_h2.sum(axis=0)
            g_h1 = (g_h2 @ W2.T) * (h1 > 0)
            grad_W1 = concat.T @ g_h1 + L2 * W1
            grad_b1 = g_h1.sum(axis=0)

            # Gradient w.r.t. concat -> embeddings
            g_concat = g_h1 @ W1.T                                # (B, d*D)
            g_emb = g_concat.reshape(BATCH, d, D)                 # (B, d, D)

            # Positional embeddings gradient (sum over batch)
            grad_E_pos = g_emb.sum(axis=0)                        # (d, D)
            # Byte embeddings gradient (scatter-add)
            grad_E_byte = np.zeros_like(E_byte)
            np.add.at(grad_E_byte, Xb.ravel(), g_emb.ravel())     # (256, D)
            grad_E_byte += L2 * E_byte
            grad_E_pos += L2 * E_pos

            grads = [grad_E_byte, grad_E_pos, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, H1, H2, C, then all arrays in order
    magic = 0x434D4C31  # 'CML1'
    header = struct.pack("<6i", magic, d, D, H1, H2, C)
    arrays = [E_byte, E_pos, W1, b1, W2, b2, W3, b3]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-concatmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (argmax). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x434D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size: header(24) + 256*D + d*D + (d*D)*H1 + H1 + H1*H2 + H2 + H2*C + C floats
    size_t expected = 24
        + 256 * D * 4
        + d * D * 4
        + (size_t)d * D * H1 * 4
        + H1 * 4
        + (size_t)H1 * H2 * 4
        + H2 * 4
        + (size_t)H2 * C * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *p = (float *)(wbuf + 24);
    float *E_byte = p; p += 256 * D;
    float *E_pos  = p; p += d * D;
    float *W1 = p; p += (size_t)d * D * H1;
    float *b1 = p; p += H1;
    float *W2 = p; p += (size_t)H1 * H2;
    float *b2 = p; p += H2;
    float *W3 = p; p += (size_t)H2 * C;
    float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float *emb = malloc(sizeof(float) * d * D);
    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding: for each position j, emb[j*D : (j+1)*D] = E_byte[xi[j]] + E_pos[j]
        for (int j = 0; j < d; j++) {
            const float *e_byte = E_byte + xi[j] * D;
            const float *e_pos  = E_pos  + j * D;
            float *dst = emb + j * D;
            for (int kk = 0; kk < D; kk++) dst[kk] = e_byte[kk] + e_pos[kk];
        }

        // Layer 1: h1 = ReLU(emb * W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * D; v++) sum += emb[v] * W1[(size_t)v * H1 + u];
            h1_buf[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: h2 = ReLU(h1 * W2 + b2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1_buf[v] * W2[(size_t)v * H2 + u];
            h2_buf[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2_buf[u] * W3[(size_t)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(h1_buf); free(h2_buf); free(logits);
    free(wbuf); if (x) free(x);
    return 0;
}
```