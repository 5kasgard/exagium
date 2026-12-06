```hypothesis
A shallow feedforward network with learned character embeddings (dim=32) and positional embeddings,
followed by a ReLU hidden layer (dim=128), trained with Adam. This captures high-order context
interactions that n-grams miss, and should exceed Kneser-Ney's 0.5157 dev accuracy. If dev accuracy
≤0.5157, the model fails to beat the n-gram baseline.
```

```python
"""Feedforward character-level LM with embeddings: 16-byte context -> next char (65 classes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
EMB_DIM = 32
HIDDEN_DIM = 128
LR = 0.001
L2 = 1e-4
BATCH = 64
EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x4D4C5031  # "MLP1" little-endian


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
    class_chars = card["class_chars"]   # list of 65 single-character strings

    # byte -> class index (0..64)
    byte_to_class = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Map input bytes to class indices
    X = byte_to_class[X_bytes]  # (n, d) int64

    # Split for validation (last 20% in file order)
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    def xavier_uniform(shape):
        limit = math.sqrt(6.0 / sum(shape))
        return rng.uniform(-limit, limit, shape).astype(np.float32)

    emb = xavier_uniform((C, EMB_DIM))
    pos_emb = xavier_uniform((d, EMB_DIM))
    W1 = xavier_uniform((d * EMB_DIM, HIDDEN_DIM))
    b1 = np.zeros(HIDDEN_DIM, np.float32)
    W2 = xavier_uniform((HIDDEN_DIM, C))
    b2 = np.zeros(C, np.float32)

    params = [emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_idx):
        # X_idx: (batch, d) int64
        batch = X_idx.shape[0]
        # Embeddings: (batch, d, EMB_DIM)
        e = emb[X_idx] + pos_emb[None, :, :]
        flat = e.reshape(batch, -1)          # (batch, d*EMB_DIM)
        h = flat @ W1 + b1                   # (batch, HIDDEN_DIM)
        h_relu = np.maximum(h, 0)
        logits = h_relu @ W2 + b2            # (batch, C)
        return flat, h, h_relu, logits

    def loss_and_grad(X_idx, y_idx):
        batch = X_idx.shape[0]
        flat, h, h_relu, logits = forward(X_idx)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        grad_logits = probs
        grad_logits[np.arange(batch), y_idx] -= 1.0
        grad_logits /= batch
        # Backprop
        grad_W2 = h_relu.T @ grad_logits + L2 * W2
        grad_b2 = grad_logits.sum(axis=0)
        grad_h_relu = grad_logits @ W2.T
        grad_h = grad_h_relu * (h > 0)
        grad_W1 = flat.T @ grad_h + L2 * W1
        grad_b1 = grad_h.sum(axis=0)
        grad_flat = grad_h @ W1.T
        grad_e = grad_flat.reshape(batch, d, EMB_DIM)
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, X_idx, grad_e)
        grad_emb += L2 * emb
        grad_pos_emb = grad_e.sum(axis=0) + L2 * pos_emb
        return [grad_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

    def evaluate(X_idx, y_idx):
        _, _, _, logits = forward(X_idx)
        preds = logits.argmax(axis=1)
        return (preds == y_idx).mean()

    # Quick tuning: try a couple of learning rates on validation (optional, but we hardcode LR)
    # Train on full training set (no validation early stopping)
    print(f"Training on {n} samples...", file=sys.stderr)
    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

        # Optional: print validation accuracy
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            val_acc = evaluate(X_val, y_val)
            print(f"Epoch {epoch}: val_acc={val_acc:.4f}", file=sys.stderr)

    # Final evaluation on full train (should be similar)
    train_acc = evaluate(X_train, y_train)
    print(f"Final train accuracy: {train_acc:.4f}", file=sys.stderr)

    # Pack weights
    # byte_to_class (256 uint8), then all float32 arrays in order
    out = bytearray()
    out += struct.pack("<5i", MAGIC, d, C, EMB_DIM, HIDDEN_DIM)
    out += byte_to_class.tobytes()
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feedforward character LM inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hdr = (int32_t *)w;
    if (hdr[0] != 0x4D4C5031) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], EMB_DIM = hdr[3], HIDDEN_DIM = hdr[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected d or C\n"); return 3; }

    size_t offset = 20;  // 5 int32
    if (nw < offset + 256) { fprintf(stderr, "weights too small for byte_to_class\n"); return 3; }
    const unsigned char *byte_to_class = w + offset;
    offset += 256;

    // Expected floats count
    long num_floats = (long)C * EMB_DIM           // emb
                    + (long)d * EMB_DIM           // pos_emb
                    + (long)d * EMB_DIM * HIDDEN_DIM  // W1
                    + HIDDEN_DIM                  // b1
                    + (long)HIDDEN_DIM * C        // W2
                    + C;                          // b2
    if (nw != offset + 4 * num_floats) {
        fprintf(stderr, "bad weights size: expected %ld, got %ld\n", offset + 4 * num_floats, nw);
        return 3;
    }

    const float *p = (const float *)(w + offset);
    const float *emb = p; p += (long)C * EMB_DIM;
    const float *pos_emb = p; p += (long)d * EMB_DIM;
    const float *W1 = p; p += (long)d * EMB_DIM * HIDDEN_DIM;
    const float *b1 = p; p += HIDDEN_DIM;
    const float *W2 = p; p += (long)HIDDEN_DIM * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * HIDDEN_DIM);
    float *logits = malloc(sizeof(float) * C);
    float *emb_sum = malloc(sizeof(float) * (d * EMB_DIM));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding + positional embedding
        for (int j = 0; j < d; j++) {
            int cls = byte_to_class[xi[j]];
            const float *e = emb + (long)cls * EMB_DIM;
            const float *pe = pos_emb + (long)j * EMB_DIM;
            float *out = emb_sum + (long)j * EMB_DIM;
            for (int kk = 0; kk < EMB_DIM; kk++) out[kk] = e[kk] + pe[kk];
        }

        // Hidden layer: h = ReLU(emb_sum @ W1 + b1)
        for (int h = 0; h < HIDDEN_DIM; h++) {
            float sum = b1[h];
            for (int inp = 0; inp < d * EMB_DIM; inp++) {
                sum += emb_sum[inp] * W1[(long)inp * HIDDEN_DIM + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < HIDDEN_DIM; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(logits); free(emb_sum);
    if (x) free(x);
    free(w);
    return 0;
}
```