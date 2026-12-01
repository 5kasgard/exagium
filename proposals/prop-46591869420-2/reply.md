```hypothesis
Family: label-mlp-emb (embedding concatenation MLP). The summing MLP (label-mlp16) loses positional interactions because it sums embeddings before the non-linearity. Concatenating embeddings preserves position information and allows the hidden layer to learn n-gram features. With embedding size 32 and hidden size 128, we expect >0.35 accuracy at ~2x linear's inference cost. Failure: if accuracy <=0.34 or inference >5000 Ir/item.
```
```python
"""label-mlp-emb: embedding concatenation MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all data.
Architecture: per-position byte embeddings (size E) concatenated -> ReLU hidden layer (size H) -> 65-class output.
Exported weights: magic 0x4D4C5045, d, E, H, C; float32 embed[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid (will be evaluated on tuning split)
GRID = {
    'E': [16, 32, 48],
    'H': [64, 128, 192],
    'lr': [1e-3, 3e-3, 1e-2],
    'l2': [1e-4, 1e-3],
    'batch': [64, 128],
    'epochs': 80,  # fixed max epochs for grid search
}
SAMPLES_PER_EPOCH = 600000  # for epoch count scaling


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    """Split last tune_frac as tuning set (preserves file order)."""
    n = X.shape[0]
    tune_size = int(n * tune_frac)
    return X[:-tune_size], y[:-tune_size], X[-tune_size:], y[-tune_size:]


def init_params(d, E, H, C, rng):
    # embeddings: d x 256 x E
    embed = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)
    # W1: (d*E) x H
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return embed, W1, b1, W2, b2


def forward(X, embed, W1, b1, W2, b2):
    """X: (n, d) uint8. Returns logits (n, C), hidden pre-activation (n, H) for backward."""
    n, d = X.shape
    E = embed.shape[2]
    # Embedding lookup and concatenation
    emb_concat = np.empty((n, d * E), np.float32)
    for j in range(d):
        emb_concat[:, j*E:(j+1)*E] = embed[j, X[:, j]]
    # Hidden layer
    hidden_pre = emb_concat @ W1 + b1
    hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
    # Output
    logits = hidden @ W2 + b2
    return logits, hidden_pre, hidden, emb_concat


def loss_and_grad(logits, y, hidden_pre, hidden, emb_concat, W1, W2, l2):
    n = logits.shape[0]
    # Softmax cross-entropy gradient
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # Output layer gradients
    grad_W2 = hidden.T @ probs + l2 * W2
    grad_b2 = probs.sum(axis=0)
    # Hidden layer gradients
    grad_hidden = probs @ W2.T
    grad_hidden[hidden_pre <= 0] = 0.0
    # Input layer gradients
    grad_W1 = emb_concat.T @ grad_hidden + l2 * W1
    grad_b1 = grad_hidden.sum(axis=0)
    # Embedding gradients
    d, E = emb_concat.shape[1] // W1.shape[1], W1.shape[1]  # not used directly
    # We'll compute embedding gradients by scattering
    return grad_W1, grad_b1, grad_W2, grad_b2, grad_hidden, probs


def train_model(X_tr, y_tr, X_val, y_val, d, C, E, H, lr, l2, batch, epochs, rng):
    embed, W1, b1, W2, b2 = init_params(d, E, H, C, rng)
    n_tr = X_tr.shape[0]
    # Adam state
    params = [embed, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0
    best_val_acc = 0.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, batch):
            idx = order[s:s+batch]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, hidden_pre, hidden, emb_concat = forward(Xb, embed, W1, b1, W2, b2)
            grad_W1, grad_b1, grad_W2, grad_b2, grad_hidden, _ = loss_and_grad(
                logits, yb, hidden_pre, hidden, emb_concat, W1, W2, l2)
            # Embedding gradients
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                # grad_hidden slice for position j
                grad_emb_j = grad_hidden @ W1[j*E:(j+1)*E, :].T  # (batch, E) -> need to scatter to 256
                # Efficient scatter: for each example, add to the corresponding byte index
                # We'll use a loop over batch (small) or use np.add.at
                for i in range(len(idx)):
                    grad_embed[j, Xb[i, j]] += grad_emb_j[i]
            grad_embed += l2 * embed
            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        logits_val, _, _, _ = forward(X_val, embed, W1, b1, W2, b2)
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    # Split tuning set (last 20%)
    X_tr, y_tr, X_val, y_val = split_train_tune(X, y, 0.2)

    rng = np.random.default_rng(SEED)
    best_score = -1.0
    best_cfg = None
    best_params = None

    # Grid search
    for E in GRID['E']:
        for H in GRID['H']:
            for lr in GRID['lr']:
                for l2 in GRID['l2']:
                    for batch in GRID['batch']:
                        # Use a fresh RNG for each config to keep deterministic
                        cfg_rng = np.random.default_rng(SEED + hash((E, H, lr, l2, batch)) % 2**32)
                        val_acc, params = train_model(
                            X_tr, y_tr, X_val, y_val, d, C, E, H, lr, l2, batch, GRID['epochs'], cfg_rng)
                        if val_acc > best_score:
                            best_score = val_acc
                            best_cfg = (E, H, lr, l2, batch)
                            best_params = params
                            print(f"New best: E={E}, H={H}, lr={lr}, l2={l2}, batch={batch}, val_acc={val_acc:.4f}")

    print(f"Best config: {best_cfg}, val_acc={best_score:.4f}")
    E, H, lr, l2, batch = best_cfg

    # Retrain on full training data with best config for same number of epochs
    # (We could also use early stopping epoch count, but we'll just use the same epochs)
    full_rng = np.random.default_rng(SEED)
    _, final_params = train_model(X, y, X_val, y_val, d, C, E, H, lr, l2, batch, GRID['epochs'], full_rng)
    embed, W1, b1, W2, b2 = final_params

    # Save weights
    magic = 0x4D4C5045  # 'MPL E' in little-endian
    out = struct.pack("<5i", magic, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-mlp-emb inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x4D4C5045, int32 d, E, H, C; float32 embed[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x4D4C5045) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *hidden_pre = malloc(sizeof(float) * H);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, sizeof(float) * E);
        }

        // Hidden layer: hidden_pre = emb_concat * W1 + b1
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) {
                sum += emb_concat[k] * W1[(long)k * H + h];
            }
            hidden_pre[h] = sum;
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = hidden * W2 + b2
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

    free(emb_concat); free(hidden_pre); free(hidden); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```