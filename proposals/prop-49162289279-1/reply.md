```hypothesis
We propose an embedding-based MLP (emb-mlp) that maps each of the 16 context bytes to a learned 32-d embedding, concatenates them, and feeds them through a single ReLU hidden layer (128 units) to predict the next character (65 classes). This captures character similarities (e.g., letters vs punctuation) and generalizes better than n-gram counting on small data. If dev accuracy does not exceed 0.5157 (label-kn) or inference cost exceeds label-gbdt (~130k Ir/item), the approach fails.
```

```python
"""Embedding MLP for next-character prediction: 16-byte context -> 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: byte->index mapping (256->65), embedding(65,32), linear(512,128)+ReLU, linear(128,65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=100. Trains on all train.in after tuning-split selection (hard-coded)."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dimension
H = 128         # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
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
    class_chars = card["class_chars"]
    C = card["classes"]          # 65
    d = card["input"]["bytes"]   # 16

    # mapping from byte value (0..255) to class index (0..64)
    byte_to_idx = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # load training data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # map context bytes to class indices
    X = byte_to_idx[X_raw]               # (N, 16) uint8
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.1, (C, E))).astype(np.float32)          # (65, 32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16) uint8
            yb = y[idx]          # (B,)

            # forward
            # embedding lookup: (B, 16, 32)
            x_emb = emb[xb]                       # (B, 16, 32)
            x_flat = x_emb.reshape(len(idx), -1)  # (B, 512)
            h_pre = x_flat @ W1 + b1              # (B, H)
            h = np.maximum(h_pre, 0)              # ReLU
            logits = h @ W2 + b2                  # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)   # (B, C)

            # backward
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = x_flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)
            # grad_h shape (B, H), W1 shape (512, H) -> grad_x_flat = grad_h @ W1.T (B, 512)
            grad_x_flat = grad_h @ W1.T                      # (B, 512)
            grad_x_emb = grad_x_flat.reshape(len(idx), d, E) # (B, 16, 32)
            # scatter add over batch and positions
            np.add.at(grad_emb, xb, grad_x_emb)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, E, H, C; then byte_to_idx[256]; emb[65*E]; W1[512*H]; b1[H]; W2[H*C]; b2[C]
    magic = 0x454D4244  # "EMBD"
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
    out += byte_to_idx.tobytes()
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x454D4244), d, E, H, C (int32); map[256] (uint8);
 * emb[C][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (all float32, little-endian). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // pointer arithmetic
    unsigned char *p = wb + 20;
    unsigned char *map = p; p += 256;
    float *emb = (float *)p; p += C * E * sizeof(float);
    float *W1 = (float *)p; p += d * E * H * sizeof(float);
    float *b1 = (float *)p; p += H * sizeof(float);
    float *W2 = (float *)p; p += H * C * sizeof(float);
    float *b2 = (float *)p;
    if (p + C * sizeof(float) != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // hidden = b1
        memcpy(hidden, b1, H * sizeof(float));
        // for each position j, add emb[map[xi[j]]] * W1[j*E : (j+1)*E, :]
        for (int j = 0; j < d; j++) {
            int idx = map[xi[j]];
            const float *e = emb + (long)idx * E;
            const float *w = W1 + (long)j * E * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int e_i = 0; e_i < E; e_i++) sum += e[e_i] * w[(long)e_i * H + h];
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // scores = b2 + hidden @ W2
        memcpy(scores, b2, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```