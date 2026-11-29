```hypothesis
Family: label-embmlp (embedding MLP). Learns per-position byte embeddings (dim 8) followed by a ReLU hidden layer (128 units) and softmax output. Factorizes the input-to-hidden weight matrix, reducing parameters vs. label-linear while capturing position interactions. Should exceed label-linear accuracy (0.3375) on dev. Failure: if accuracy ≤ 0.3375 or inference cost exceeds label-linear significantly.
```

```python
"""Embedding MLP for next-character prediction: per-position byte embeddings -> ReLU hidden -> softmax.
Exports the same table format as label-linear (magic 0x54424C31) for fast inference.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
D = 8          # embedding dimension per position
H = 128        # hidden layer size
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    # Embeddings: list of 16 arrays, each (256, D)
    E = [(rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32) for _ in range(d)]
    # Hidden weights: (d*D, H)
    W_h = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    # Output weights: (H, C)
    W_o = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_o = np.zeros(C, dtype=np.float32)

    params = [E, W_h, b_h, W_o, b_o]
    # Adam state: for each parameter array, (m, v)
    state = []
    for p in params:
        if isinstance(p, list):
            state.append([(np.zeros_like(arr), np.zeros_like(arr)) for arr in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]          # (batch,)
            batch_size = len(yb)

            # Forward pass
            # Embedding lookup: concatenate embeddings for each position
            Z = np.empty((batch_size, d * D), dtype=np.float32)
            for j in range(d):
                Z[:, j*D:(j+1)*D] = E[j][xb[:, j]]
            # Hidden layer
            A = Z @ W_h + b_h                     # (batch, H)
            H_act = np.maximum(A, 0)              # ReLU
            # Output layer
            logits = H_act @ W_o + b_o            # (batch, C)
            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(batch_size), yb] -= 1.0
            dlogits = (probs / batch_size).astype(np.float32)

            # Backward pass
            # Output layer
            dW_o = H_act.T @ dlogits + L2 * W_o
            db_o = dlogits.sum(axis=0)
            dH_act = dlogits @ W_o.T
            # ReLU
            dA = dH_act * (A > 0).astype(np.float32)
            # Hidden layer
            dW_h = Z.T @ dA + L2 * W_h
            db_h = dA.sum(axis=0)
            dZ = dA @ W_h.T                       # (batch, d*D)
            # Embeddings
            dE = [np.zeros((256, D), dtype=np.float32) for _ in range(d)]
            for j in range(d):
                np.add.at(dE[j], xb[:, j], dZ[:, j*D:(j+1)*D])
                dE[j] += L2 * E[j]

            # Adam updates
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # Helper to update a single array
            def adam_update(param, grad, m, v):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # Update embeddings
            for j in range(d):
                m, v = state[0][j]
                adam_update(E[j], dE[j], m, v)
            # Update W_h, b_h
            m, v = state[1]
            adam_update(W_h, dW_h, m, v)
            m, v = state[2]
            adam_update(b_h, db_h, m, v)
            # Update W_o, b_o
            m, v = state[3]
            adam_update(W_o, dW_o, m, v)
            m, v = state[4]
            adam_update(b_o, db_o, m, v)

    # Export weights in label-linear table format
    # Compute T[j][b] = E[j][b] @ W_h_segment[j]  -> shape (d, 256, H)
    T = np.empty((d, 256, H), dtype=np.float32)
    for j in range(d):
        seg = W_h[j*D:(j+1)*D, :]                # (D, H)
        T[j] = E[j] @ seg                        # (256, H)

    # Pack binary: magic, d, H, C; then T (d*256*H floats), b1 (H), W2 (H*C), b2 (C)
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_o.astype("<f4").tobytes()
    out += b_o.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```