```hypothesis
Family: label-mlp3 — a three-layer MLP with byte embeddings. Each of the 16 context bytes is mapped to a 64‑dim embedding; the 16 embeddings are concatenated (1024‑dim) and passed through two ReLU hidden layers (256 and 128 units) before a final linear layer to 65 classes. This architecture preserves positional information (unlike summed embeddings) and has enough capacity to model longer‑range dependencies that n‑gram methods miss. Trained with Adam (lr=1e‑3, L2=1e‑5) on all 24k examples. Expected dev accuracy >0.5157; if it falls short, it indicates that fixed‑context feedforward nets cannot surpass interpolated Kneser‑Ney on this task.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (fixed, no tuning split used)
E = 64          # embedding dimension
H1 = 256        # first hidden layer size
H2 = 128        # second hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]          # 65
    d = card["input"]["bytes"]   # 16
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    N = len(X_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(N, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)  # class indices 0..64

    rng = np.random.default_rng(SEED)

    # Parameters
    Embed = rng.normal(0, 0.01, size=(256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H1), size=(H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0/H2), size=(H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [Embed, W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            emb = Embed[x_batch]                 # (B, d, E)
            flat = emb.reshape(B, d*E)           # (B, d*E)
            h1 = flat @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3           # (B, C)

            # Cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            # Backprop
            grad_W3 = h2_relu.T @ grad_logits + L2 * W3
            grad_b3 = np.sum(grad_logits, axis=0)
            grad_h2_relu = grad_logits @ W3.T

            grad_h2 = grad_h2_relu * (h2 > 0)
            grad_W2 = h1_relu.T @ grad_h2 + L2 * W2
            grad_b2 = np.sum(grad_h2, axis=0)
            grad_h1_relu = grad_h2 @ W2.T

            grad_h1 = grad_h1_relu * (h1 > 0)
            grad_W1 = flat.T @ grad_h1 + L2 * W1
            grad_b1 = np.sum(grad_h1, axis=0)
            grad_flat = grad_h1 @ W1.T

            grad_emb = grad_flat.reshape(B, d, E)
            grad_Embed = np.zeros_like(Embed)
            np.add.at(grad_Embed, x_batch, grad_emb)
            grad_Embed += L2 * Embed

            grads = [grad_Embed, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x4D4C5033  # "MLP3"
    header = struct.pack("<7i", magic, d, E, H1, H2, C, 0)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        for arr in params:
            f.write(arr.astype("<f4").tobytes())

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x4D4C5033) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || E != 64 || H1 != 256 || H2 != 128 || C != 65) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected_floats = 256L*E + (long)d*E*H1 + H1 + (long)H1*H2 + H2 + (long)H2*C + C;
    if (nw != 28 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *Embed = p; p += 256 * E;
    const float *W1 = p; p += d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_concat = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = Embed + xi[j] * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }

        // Layer 1: (d*E) -> H1, ReLU
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            const float *w = W1 + u; // column-major? W1 is (d*E, H1) stored row-major: W1[row*H1 + col]
            // Actually W1 is stored as (d*E) rows, H1 columns. So element (row, col) at W1[row*H1 + col].
            // We need row * W1[row, u] for each row.
            for (int row = 0; row < d*E; row++) {
                sum += emb_concat[row] * W1[row * H1 + u];
            }
            h1[u] = sum > 0 ? sum : 0;
        }

        // Layer 2: H1 -> H2, ReLU
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) {
                sum += h1[u] * W2[u * H2 + v];
            }
            h2[v] = sum > 0 ? sum : 0;
        }

        // Output: H2 -> C
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) {
                sum += h2[v] * W3[v * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```