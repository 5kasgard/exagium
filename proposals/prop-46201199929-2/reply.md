```hypothesis
We propose a "label-embedmlp" family: shared byte embeddings (65×8) for each of 16 context positions,
concatenated and fed through a 64-unit ReLU hidden layer to 65-class output. This captures positional
n-gram interactions nonlinearly with far fewer parameters than label-linear’s 16×256 one-hot weights,
and should exceed label-linear’s 0.3375 accuracy at ~2× its instruction cost. If dev accuracy ≤0.34
or Ir/item >15000, the hypothesis fails.
```

```python
"""label-embedmlp: shared embeddings + one hidden ReLU layer for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters
EMBED_DIM = 8
HIDDEN = 64
SEED = 1
LR_CANDIDATES = [0.001, 0.003, 0.01]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_TUNE = 10
MAX_EPOCHS_FULL = 30
SAMPLES_PER_EPOCH = 600000  # for epoch count ceiling

MAGIC = 0x454D4244  # 'EMBD' in little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_byte_to_index(class_chars):
    """Map each byte value (0-255) to class index 0-64, default 0."""
    table = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        table[ord(ch)] = idx
    return table


def init_params(rng, vocab_size, d, embed_dim, H, C):
    # embeddings: vocab_size x embed_dim
    scale = math.sqrt(6.0 / vocab_size)
    emb = (rng.uniform(-1, 1, (vocab_size, embed_dim)) * scale).astype(np.float32)
    # W1: (d*embed_dim) x H
    in_dim = d * embed_dim
    scale1 = math.sqrt(6.0 / in_dim)
    W1 = (rng.uniform(-1, 1, (in_dim, H)) * scale1).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    scale2 = math.sqrt(6.0 / H)
    W2 = (rng.uniform(-1, 1, (H, C)) * scale2).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2


def forward(emb, W1, b1, W2, b2, X_idx, d, embed_dim, H, C):
    """X_idx: (n, d) int indices. Returns logits (n, C)."""
    n = X_idx.shape[0]
    # Embedding lookup: (n, d, embed_dim)
    emb_seq = emb[X_idx]  # (n, d, embed_dim)
    # Flatten to (n, d*embed_dim)
    flat = emb_seq.reshape(n, -1)
    # Hidden layer
    hidden = flat @ W1 + b1
    np.maximum(hidden, 0, out=hidden)  # ReLU in-place
    # Output
    logits = hidden @ W2 + b2
    return logits


def loss_and_grad(emb, W1, b1, W2, b2, X_idx, y, d, embed_dim, H, C, L2):
    n = X_idx.shape[0]
    # Forward
    emb_seq = emb[X_idx]  # (n, d, embed_dim)
    flat = emb_seq.reshape(n, -1)
    hidden_pre = flat @ W1 + b1
    hidden = np.maximum(hidden_pre, 0)
    logits = hidden @ W2 + b2
    # Softmax + cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # Loss
    ce = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    l2_loss = L2 * (np.sum(emb*emb) + np.sum(W1*W1) + np.sum(W2*W2))
    loss = ce + l2_loss
    # Backward
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # Output layer grads
    dW2 = hidden.T @ dlogits + 2 * L2 * W2
    db2 = dlogits.sum(axis=0)
    # Hidden layer grads
    dhidden = dlogits @ W2.T
    dhidden[hidden_pre <= 0] = 0.0
    # First layer grads
    dW1 = flat.T @ dhidden + 2 * L2 * W1
    db1 = dhidden.sum(axis=0)
    # Embedding grads
    demb = np.zeros_like(emb)
    # dflat = dhidden @ W1.T  (n, d*embed_dim)
    dflat = dhidden @ W1.T
    demb_seq = dflat.reshape(n, d, embed_dim)
    # Accumulate gradients for each position
    np.add.at(demb, X_idx, demb_seq)
    demb += 2 * L2 * emb
    return loss, (demb, dW1, db1, dW2, db2)


def adam_update(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(emb, W1, b1, W2, b2, X_idx, y, d, embed_dim, H, C):
    logits = forward(emb, W1, b1, W2, b2, X_idx, d, embed_dim, H, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def pack_weights(emb, W1, b1, W2, b2, byte_to_index, d, embed_dim, H, C):
    """Serialize weights to bytes."""
    # Header: magic, d, embed_dim, H, C, vocab_size (==C)
    header = struct.pack("<5i", MAGIC, d, embed_dim, H, C)
    # byte_to_index: 256 uint8
    bti_bytes = byte_to_index.tobytes()
    # Embedding matrix: vocab_size * embed_dim floats (row-major)
    emb_bytes = emb.astype("<f4").tobytes()
    # W1: (d*embed_dim) * H
    W1_bytes = W1.astype("<f4").tobytes()
    # b1: H
    b1_bytes = b1.astype("<f4").tobytes()
    # W2: H * C
    W2_bytes = W2.astype("<f4").tobytes()
    # b2: C
    b2_bytes = b2.astype("<f4").tobytes()
    return header + bti_bytes + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    vocab_size = len(class_chars)
    assert vocab_size == C

    # Load data
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    assert len(y_recs) == n
    # Convert to indices
    byte_to_index = build_byte_to_index(class_chars)
    X_idx = np.zeros((n, d), dtype=np.uint8)
    for i, rec in enumerate(X_recs):
        assert len(rec) == d
        X_idx[i] = byte_to_index[np.frombuffer(rec, dtype=np.uint8)]
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, X_tune = X_idx[:split], X_idx[split:]
    y_train, y_tune = y[:split], y[split:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # Hyperparameter search on tuning set
    best_lr = LR_CANDIDATES[0]
    best_acc = -1.0
    for lr in LR_CANDIDATES:
        # Initialize
        emb, W1, b1, W2, b2 = init_params(rng, vocab_size, d, EMBED_DIM, HIDDEN, C)
        params = [emb, W1, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        epochs = min(MAX_EPOCHS_TUNE, math.ceil(SAMPLES_PER_EPOCH / n_train))
        for _ in range(epochs):
            order = rng.permutation(n_train)
            for s in range(0, n_train, BATCH):
                idx = order[s:s+BATCH]
                xi, yi = X_train[idx], y_train[idx]
                loss, grads = loss_and_grad(emb, W1, b1, W2, b2, xi, yi,
                                             d, EMBED_DIM, HIDDEN, C, L2)
                t += 1
                adam_update(params, grads, state, t, lr)
        acc = accuracy(emb, W1, b1, W2, b2, X_tune, y_tune, d, EMBED_DIM, HIDDEN, C)
        if acc > best_acc:
            best_acc = acc
            best_lr = lr

    # Retrain on full data with best_lr
    emb, W1, b1, W2, b2 = init_params(rng, vocab_size, d, EMBED_DIM, HIDDEN, C)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES_PER_EPOCH / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X_idx[idx], y[idx]
            loss, grads = loss_and_grad(emb, W1, b1, W2, b2, xi, yi,
                                         d, EMBED_DIM, HIDDEN, C, L2)
            t += 1
            adam_update(params, grads, state, t, best_lr)

    # Write weights
    out_bytes = pack_weights(emb, W1, b1, W2, b2, byte_to_index, d, EMBED_DIM, HIDDEN, C)
    open(sys.argv[4], "wb").write(out_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(4), d(4), embed_dim(4), H(4), C(4), byte_to_index[256],
 *   emb[vocab*embed_dim], W1[(d*embed_dim)*H], b1[H], W2[H*C], b2[C] (all float32 little-endian). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], embed_dim = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || embed_dim != 8 || H != 64) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int vocab = C;
    int in_dim = d * embed_dim;
    long expected = 20 + 256 + (long)vocab * embed_dim * 4 + (long)in_dim * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *byte_to_index = wbuf + 20;
    float *emb = (float *)(wbuf + 20 + 256);
    float *W1 = emb + (long)vocab * embed_dim;
    float *b1 = W1 + (long)in_dim * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenate
        float *emb_concat = malloc(sizeof(float) * in_dim);
        for (int j = 0; j < d; j++) {
            int idx = byte_to_index[xi[j]];
            const float *e = emb + (long)idx * embed_dim;
            memcpy(emb_concat + j * embed_dim, e, embed_dim * sizeof(float));
        }

        // Hidden layer: hidden = ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int id = 0; id < in_dim; id++) {
                sum += emb_concat[id] * W1[(long)id * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        free(emb_concat);

        // Output layer: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden);
    free(logits);
    if (x) free(x);
    free(wbuf);
    return 0;
}
```