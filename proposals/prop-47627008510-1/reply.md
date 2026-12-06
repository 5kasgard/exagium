```hypothesis
Family: label-embed-mlp. Shared 65×32 character embeddings for each of 16 context positions, concatenated into 512-d vector, passed through a 128-unit ReLU hidden layer to 65-class output. Embeddings capture character similarities; MLP models non-linear context interactions. Beats Kneser-Ney by learning distributed representations and high-order dependencies. Failure if dev accuracy ≤ 0.5157 or inference cost > 2× label-linear.
```

```python
"""label-embed-mlp: character embedding + 1-hidden-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
D = 32          # embedding dimension
H = 128         # hidden units
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 30
VALID_FRAC = 0.2  # last 20% for validation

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
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    # Build byte->class index map (0..64), unknown->0
    byte_to_class = np.full(256, 0, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Map input bytes to class indices
    X = byte_to_class[X_bytes]

    n = X.shape[0]
    val_size = int(n * VALID_FRAC)
    train_size = n - val_size

    # Split for validation (last 20% in file order)
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (C, D)) * math.sqrt(6.0 / C)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_idx):
        # X_idx: (batch, d) int32
        batch = X_idx.shape[0]
        # Embedding lookup: (batch, d, D)
        x_emb = emb[X_idx].reshape(batch, d * D)
        h = x_emb @ W1 + b1
        h_relu = np.maximum(h, 0)
        logits = h_relu @ W2 + b2
        return logits, h_relu, x_emb

    def loss_and_grad(X_idx, y_idx):
        batch = X_idx.shape[0]
        logits, h_relu, x_emb = forward(X_idx)
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), y_idx] + 1e-12).mean()
        # Gradients
        dlogits = probs
        dlogits[np.arange(batch), y_idx] -= 1.0
        dlogits /= batch
        # Output layer
        grad_W2 = h_relu.T @ dlogits + L2 * W2
        grad_b2 = dlogits.sum(axis=0)
        # Hidden layer
        dhidden = dlogits @ W2.T
        dhidden[h_relu == 0] = 0.0
        grad_W1 = x_emb.T @ dhidden + L2 * W1
        grad_b1 = dhidden.sum(axis=0)
        # Embedding layer
        demb = np.zeros_like(emb)
        # dhidden @ W1.T -> (batch, d*D) -> reshape (batch, d, D)
        dx_emb = (dhidden @ W1.T).reshape(batch, d, D)
        for j in range(d):
            idx = X_idx[:, j]
            np.add.at(demb, idx, dx_emb[:, j, :])
        grad_emb = demb + L2 * emb
        return loss, [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

    def evaluate(X_idx, y_idx):
        logits, _, _ = forward(X_idx)
        preds = logits.argmax(axis=1)
        return (preds == y_idx).mean()

    # Adam optimizer
    t = 0
    best_val = -1.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
        # Early stopping could be added, but keep simple

    # Use best params
    emb, W1, b1, W2, b2 = best_params

    # Write weights.bin
    # Header: magic, d, D, H, C
    magic = 0x454D424C  # 'LBME'
    header = struct.pack("<5I", magic, d, D, H, C)
    # Mapping table (256 bytes)
    map_bytes = byte_to_class.tobytes()
    # Parameters in little-endian float32
    out = header + map_bytes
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
/* label-embed-mlp inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)w;
    if (hd[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t map_off = 20;
    size_t emb_off = map_off + 256;
    size_t W1_off = emb_off + 65 * D * 4;
    size_t b1_off = W1_off + (d * D) * H * 4;
    size_t W2_off = b1_off + H * 4;
    size_t b2_off = W2_off + H * C * 4;
    if (nw != (long)b2_off + C * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *map = w + map_off;
    const float *emb = (const float *)(w + emb_off);
    const float *W1 = (const float *)(w + W1_off);
    const float *b1 = (const float *)(w + b1_off);
    const float *W2 = (const float *)(w + W2_off);
    const float *b2 = (const float *)(w + b2_off);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            int cls = map[xi[j]];
            const float *e = emb + cls * D;
            memcpy(x_emb + j * D, e, D * sizeof(float));
        }
        // Hidden layer: x_emb @ W1 + b1, ReLU
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * D; k++) sum += x_emb[k] * W1[k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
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