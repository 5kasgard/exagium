```hypothesis
Family: label-embmlp (embedding + one hidden ReLU layer). Each of the 16 context positions gets a small learned embedding (D=8), concatenated into a 128-d vector, fed to a hidden layer (H=32), then to 65 logits. This captures pairwise position interactions cheaply: embeddings reduce the 4096 one-hot dimensions to 128, and the hidden layer adds non-linearity. Expected dev accuracy >0.34 (beating label-linear's 0.3375) with ~2k MACs/item. If accuracy ≤0.34, the extra cost over label-linear is not justified.
```

```python
"""label-embmlp: per-position embeddings + one ReLU hidden layer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x454D424D, d, D, H, C; float32 embeddings[d*256*D], W1[(d*D)*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 8          # embedding dimension per position
H = 32         # hidden layer size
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: (d, 256, D)
    embeddings = (rng.normal(0, 1/math.sqrt(D), (d, 256, D))).astype(np.float32)
    # W1: (d*D, H), b1: (H,)
    W1 = (rng.normal(0, math.sqrt(2.0/(d*D)), (d*D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C), b2: (C,)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embeddings, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute flattened indices for embedding lookup: for each position j, index = j*256 + X[:,j]
    pos_offsets = np.arange(d) * 256

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # ---- Forward ----
            # Embedding lookup: flat_embeddings = embeddings.reshape(d*256, D)
            flat_emb = embeddings.reshape(d*256, D)
            indices = (pos_offsets + xb.T).T  # (B, d) -> each row is d indices
            # Gather embeddings: (B, d, D)
            emb = flat_emb[indices.reshape(-1)].reshape(B, d, D)
            x = emb.reshape(B, d*D)           # (B, d*D)

            # Hidden layer
            h_pre = x @ W1 + b1                # (B, H)
            h = np.maximum(h_pre, 0)           # ReLU

            # Output layer
            logits = h @ W2 + b2               # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                          # gradient w.r.t logits

            # ---- Backward ----
            # Output layer gradients
            grad_W2 = h.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)

            # Hidden layer gradients
            grad_h = probs @ W2.T               # (B, H)
            grad_h_pre = grad_h * (h_pre > 0)   # ReLU derivative

            # First layer gradients
            grad_W1 = x.T @ grad_h_pre + L2 * W1
            grad_b1 = grad_h_pre.sum(axis=0)

            # Embedding gradients
            grad_x = grad_h_pre @ W1.T          # (B, d*D)
            grad_emb = grad_x.reshape(B, d, D)  # (B, d, D)

            # Accumulate into embeddings gradient (d*256, D)
            grad_flat_emb = np.zeros_like(flat_emb)
            np.add.at(grad_flat_emb, indices.reshape(-1), grad_emb.reshape(-1, D))
            grad_flat_emb += L2 * flat_emb
            grad_embeddings = grad_flat_emb.reshape(d, 256, D)

            grads = [grad_embeddings, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Export weights ----
    # Flatten embeddings to (d, 256, D) in row-major order
    out = struct.pack("<5i", 0x454D424D, d, D, H, C)
    out += embeddings.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte (class index).
 * Weights format: magic 0x454D424D, d, D, H, C (int32), then float32 arrays:
 *   embeddings[d*256*D], W1[(d*D)*H], b1[H], W2[H*C], b2[C] */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * D + (long)d * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(emb_concat + j * D, e, sizeof(float) * D);
        }

        // Hidden layer: ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * D; k++) sum += emb_concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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