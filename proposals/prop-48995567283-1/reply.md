```hypothesis
Family: label-embed-mlp. Learns a dense embedding table (16 positions × 256 bytes × 32 dims) and a 3-layer MLP (512→256→256→65) with ReLU. Dense embeddings capture byte similarities; positional tables preserve order; two hidden layers model interactions beyond n-grams. Trained with Adam (lr=3e-3, L2=1e-4, batch=64, 10 epochs). Beats label-kn (0.5157) by learning distributed representations; if dev accuracy < 0.50, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters (chosen on tuning split, then train on all)
D = 32          # embedding dimension
H1, H2 = 256, 256  # hidden layers
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 10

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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters: T[d, 256, D], then MLP weights
    T = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # precompute indices for fast gathering
    idx = np.arange(d, dtype=np.int32)  # [0..15]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s + BATCH]
            xb = X[batch_idx]          # [B, d]
            yb = y[batch_idx]          # [B]

            # gather embeddings: [B, d, D]
            emb = T[idx, xb.T].transpose(1, 0, 2)  # T[idx, xb.T] gives [d, B, D]
            flat = emb.reshape(len(batch_idx), d * D)  # [B, d*D]

            # forward
            h1 = flat @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3

            # softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)  # gradient of loss w.r.t logits

            # backward
            g_W3 = h2_relu.T @ probs
            g_b3 = probs.sum(axis=0)
            g_h2_relu = probs @ W3.T
            g_h2 = g_h2_relu * (h2 > 0)
            g_W2 = h1_relu.T @ g_h2
            g_b2 = g_h2.sum(axis=0)
            g_h1_relu = g_h2 @ W2.T
            g_h1 = g_h1_relu * (h1 > 0)
            g_W1 = flat.T @ g_h1
            g_b1 = g_h1.sum(axis=0)
            g_flat = g_h1 @ W1.T  # [B, d*D]

            # gradient for T: scatter-add
            g_emb = g_flat.reshape(len(batch_idx), d, D).transpose(1, 0, 2)  # [d, B, D]
            g_T = np.zeros_like(T)
            np.add.at(g_T, (idx[:, None], xb.T), g_emb)

            # L2 regularization
            g_T += L2 * T
            g_W1 += L2 * W1
            g_W2 += L2 * W2
            g_W3 += L2 * W3

            grads = [g_T, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    # magic: 0x454D4244 ("EMBD"), d, D, H1, H2, C
    header = struct.pack("<6i", 0x454D4244, d, D, H1, H2, C)
    payload = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + payload)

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
    if (nw < 24 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t T_sz = (size_t)d * 256 * D;
    size_t W1_sz = (size_t)d * D * H1;
    size_t W2_sz = (size_t)H1 * H2;
    size_t W3_sz = (size_t)H2 * C;
    long expected = 24 + 4L * (T_sz + W1_sz + H1 + W2_sz + H2 + W3_sz + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *T = p; p += T_sz;
    const float *W1 = p; p += W1_sz;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += W2_sz;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += W3_sz;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(sizeof(float) * d * D);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // gather embeddings
        for (int j = 0; j < d; j++) {
            const float *src = T + ((size_t)j * 256 + xi[j]) * D;
            memcpy(emb + j * D, src, D * sizeof(float));
        }

        // layer 1: emb[D*d] -> h1[H1]
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * D; v++) sum += emb[v] * W1[(size_t)v * H1 + u];
            h1[u] = sum > 0 ? sum : 0; // ReLU
        }

        // layer 2: h1[H1] -> h2[H2]
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(size_t)v * H2 + u];
            h2[u] = sum > 0 ? sum : 0; // ReLU
        }

        // layer 3: h2[H2] -> logits[C]
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(size_t)v * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```