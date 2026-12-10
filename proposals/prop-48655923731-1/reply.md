```hypothesis
Family: label-embsum (Deep Averaging Network with position-specific embeddings and ReLU).
Why: Character-level language modeling benefits from distributed representations that share statistical strength across positions and characters. A low-rank factorization of the position-character interaction (16 positions × 65 chars → D=64) with a pointwise non-linearity captures non-linear n-gram effects while remaining extremely compact and fast. This should beat label-kn (0.5157) by generalizing better to rare contexts.
Failure signal: Dev accuracy ≤ 0.51 indicates the factorization is too restrictive or optimization failed.
```
```python
"""label-embsum: Deep Averaging Network with position-specific embeddings and ReLU.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 16 positions, 65 chars, embedding dim D=64.
  For each position p: embedding matrix E_p [65, D].
  Hidden: h = sum_p ReLU(E_p[x_p])  (size D)
  Logits: h @ W + b  (W [D, 65], b [65])
Training: Adam lr=1e-3, L2=1e-5, batch=256, epochs=60 (early stop on last 20% tuning split).
Exported weights: magic 0x454D4253, d, D, C; float32 E[16,65,D], W[D,C], b[C]."""
import json, math, struct, sys

import numpy as np

D = 64
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
EPOCHS = 60
PATIENCE = 5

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
    class_chars = card["class_chars"]   # list of 65 single-char strings
    # Build byte->index map (0..64)
    byte_to_idx = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    # Map to indices
    X = byte_to_idx[X_bytes]
    y = byte_to_idx[y_bytes]
    # Sanity
    assert (X >= 0).all() and (y >= 0).all()
    n = X.shape[0]

    # Split tuning (last 20%) for early stopping
    split = int(n * 0.8)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # E: [16, 65, D]
    E = rng.normal(0, 0.01, size=(d, 65, D)).astype(np.float32)
    W = rng.normal(0, 0.01, size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [E, W, b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None
    patience = 0

    def forward(X_batch):
        # X_batch: [B, 16] int32
        B = X_batch.shape[0]
        h = np.zeros((B, D), dtype=np.float32)
        for p in range(d):
            # Embedding lookup: E[p, X_batch[:, p], :]
            h += np.maximum(E[p, X_batch[:, p]], 0.0)  # ReLU
        logits = h @ W + b  # [B, C]
        return logits, h

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, h = forward(X_batch)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        grad_logits = probs
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        # Gradients
        grad_W = h.T @ grad_logits + L2 * W
        grad_b = grad_logits.sum(axis=0)
        # Backprop to h
        grad_h = grad_logits @ W.T  # [B, D]
        # Backprop through ReLU and sum
        grad_E = np.zeros_like(E)
        for p in range(d):
            # ReLU mask
            mask = (E[p, X_batch[:, p]] > 0).astype(np.float32)  # [B, D]
            grad_h_p = grad_h * mask
            # Scatter add to grad_E[p]
            np.add.at(grad_E[p], X_batch[:, p], grad_h_p)
        grad_E += L2 * E
        return grad_E, grad_W, grad_b, (probs.argmax(axis=1) == y_batch).mean()

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X_tr[idx], y_tr[idx]
            grad_E, grad_W, grad_b, _ = loss_and_grad(X_batch, y_batch)
            t += 1
            grads = [grad_E, grad_W, grad_b]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        val_logits, _ = forward(X_val)
        val_acc = (val_logits.argmax(axis=1) == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    # Use best params
    if best_params is not None:
        E, W, b = best_params

    # Write weights.bin
    # Magic: 0x454D4253 ("EMBS" little-endian)
    magic = 0x454D4253
    header = struct.pack("<4i", magic, d, D, C)
    # E [d, 65, D] -> flatten in order p, char, dim
    out = header + E.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embsum inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (raw). Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x454D4253), d, D, C (int32 each), then float32 E[d,65,D], W[D,C], b[C]. */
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

/* Hardcoded byte->class index mapping for tinyshakespeare 65 chars */
static int8_t byte_to_idx[256];

static void init_mapping() {
    for (int i = 0; i < 256; i++) byte_to_idx[i] = -1;
    const char *chars = "\n !$\&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) byte_to_idx[(unsigned char)chars[i]] = i;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_mapping();

    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D4253) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    long expected = 16 + 4L * ((long)d * 65 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 65 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, D * sizeof(float));
        for (int p = 0; p < d; p++) {
            int idx = byte_to_idx[xi[p]];
            if (idx < 0) { fprintf(stderr, "invalid byte %d at pos %d\n", xi[p], p); return 3; }
            const float *emb = E + ((long)p * 65 + idx) * D;
            for (int j = 0; j < D; j++) {
                float v = emb[j];
                if (v > 0.0f) h[j] += v;  // ReLU
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < D; j++) sum += h[j] * W[(long)j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```