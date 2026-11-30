```hypothesis
Family: label-embmlp (embedding + one hidden layer MLP). 
Why: The linear model uses one-hot vectors (4096 dim) which cannot capture similarities between characters. Learned embeddings (e.g., 32 dim) reduce parameters and group similar chars, while a hidden layer (e.g., 128 units) adds non-linearity. This should beat label-linear (33.75%) and approach label-gbdt (39.23%) with lower inference cost than GBDT.
Failure: If dev accuracy ≤ 33.75% or inference cost exceeds label-linear by >2x, the family does not improve the trade-off.
```

```python
"""label-embmlp: Embedding + one hidden layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train.
Architecture: shared embedding (256 x D) -> concat 16 positions (16*D) -> ReLU hidden (H) -> linear 65.
Exported weights: magic 0x454D424C, d=16, D, H, C=65; float32 emb[256*D], W1[16*D*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Fixed seed for final training; grid search uses its own seed.
SEED = 42
# Grid search space (small to fit time)
GRID = {
    'D': [16, 32],
    'H': [64, 128],
    'LR': [1e-3, 3e-3],
    'L2': [1e-4, 1e-5],
}
BATCH = 64
MAX_EPOCHS = 50
SAMPLES_PER_EPOCH = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_model(X, y, X_val, y_val, D, H, LR, L2, rng, epochs):
    """Train on (X,y), validate on (X_val,y_val). Return (params, val_acc)."""
    n, d = X.shape
    C = 65
    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (16 * D, H)) * math.sqrt(6.0 / (16 * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute one-hot indices for embedding lookup: for each position, we need to add emb[x[:,j]]
    # We'll do embedding lookup by indexing.
    t = 0
    best_val_acc = 0.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward
            # Embedding: for each position j, get emb[xb[:,j]] -> (B, D)
            emb_seq = np.zeros((len(yb), 16 * D), np.float32)
            for j in range(16):
                emb_seq[:, j*D:(j+1)*D] = emb[xb[:, j]]
            # Hidden
            h_pre = emb_seq @ W1 + b1
            h = np.maximum(h_pre, 0)
            # Output
            logits = h @ W2 + b2
            # Loss gradient (cross-entropy)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = (probs / len(yb)).astype(np.float32)
            # Backprop
            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h = grad_out @ W2.T
            grad_h[h_pre <= 0] = 0
            grad_W1 = emb_seq.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradients: accumulate per position
            grad_emb = np.zeros_like(emb)
            for j in range(16):
                grad_emb_j = np.zeros((256, D), np.float32)
                # scatter add: for each sample, add grad_h_part to grad_emb_j[xb[:,j]]
                grad_h_part = grad_h[:, j*D:(j+1)*D]
                np.add.at(grad_emb_j, xb[:, j], grad_h_part)
                grad_emb += grad_emb_j
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        if X_val is not None:
            emb_seq_val = np.zeros((len(y_val), 16 * D), np.float32)
            for j in range(16):
                emb_seq_val[:, j*D:(j+1)*D] = emb[X_val[:, j]]
            h_val = np.maximum(emb_seq_val @ W1 + b1, 0)
            logits_val = h_val @ W2 + b2
            val_acc = accuracy(logits_val, y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
    if best_params is not None:
        params = best_params
    return params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(1)  # fixed seed for grid search
    best_score = -1
    best_hparams = None
    best_params = None

    # Grid search
    for D in GRID['D']:
        for H in GRID['H']:
            for LR in GRID['LR']:
                for L2 in GRID['L2']:
                    params, val_acc = train_model(X_train, y_train, X_val, y_val, D, H, LR, L2, rng,
                                                  epochs=min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / len(X_train))))
                    if val_acc > best_score:
                        best_score = val_acc
                        best_hparams = (D, H, LR, L2)
                        best_params = params
    D, H, LR, L2 = best_hparams
    # Retrain on full data with best hyperparameters (no validation, just fixed epochs)
    rng_final = np.random.default_rng(SEED)
    epochs_final = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    params, _ = train_model(X, y, None, None, D, H, LR, L2, rng_final, epochs_final)
    emb, W1, b1, W2, b2 = params

    # Write weights.bin
    magic = 0x454D424C  # 'EMBL' in little-endian? Actually 0x4C424D45? We'll use 0x454D424C as unique.
    header = struct.pack("<5i", magic, 16, D, H, 65)
    out = header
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic(0x454D424C), d=16, D, H, C=65 (int32 each),
 * then float32 arrays: emb[256*D], W1[16*D*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (256L * D + 16L * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * D;
    const float *b1 = W1 + 16L * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * 16 * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        // Embedding lookup and concatenation
        for (int j = 0; j < 16; j++) {
            const float *e = emb + (long)xi[j] * D;
            memcpy(emb_concat + j * D, e, D * sizeof(float));
        }
        // Hidden layer: ReLU(emb_concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < 16 * D; idx++) {
                sum += emb_concat[idx] * W1[(long)idx * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer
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
    return 0;
}
```