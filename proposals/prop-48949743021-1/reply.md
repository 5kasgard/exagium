```hypothesis
Family: label-embed (positional embeddings + MLP). Each of the 16 context positions gets a learned embedding vector; concatenated embeddings feed a ReLU hidden layer then a linear output. This captures position-specific character interactions better than n-grams or linear models, and is more parameter-efficient than one-hot. If dev accuracy ≤ 0.5157 (label‑KN) or CPU cost exceeds label‑gbdt, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed training hyperparameters (can be tuned on the tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid for tuning
EMBED_DIMS = [4, 8, 16]
HIDDEN_SIZES = [0, 32, 64, 128]  # 0 means linear on top of embeddings

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(rng, d, E, H, C):
    """Initialize all parameters as a list of arrays."""
    params = []
    # Embeddings: [d, 256, E]
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)
    params.append(emb)
    if H:
        # W1: [d*E, H], b1: [H]
        W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        params.append(W1); params.append(b1)
        # W2: [H, C], b2: [C]
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params.append(W2); params.append(b2)
    else:
        # W_out: [d*E, C], b_out: [C]
        W_out = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params.append(W_out); params.append(b_out)
    return params

def forward(params, X_emb, H):
    """X_emb: [batch, d*E]"""
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        hidden = X_emb @ W1 + b1
        hidden = np.maximum(hidden, 0)
        logits = hidden @ W2 + b2
    else:
        W_out, b_out = params[1], params[2]
        logits = X_emb @ W_out + b_out
    return logits

def loss_and_grad(params, X_emb, y, H, C, L2):
    batch = X_emb.shape[0]
    logits = forward(params, X_emb, H)
    # Softmax cross-entropy
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    grad_logits = probs / batch  # [batch, C]
    # Gradients
    grads = [np.zeros_like(p) for p in params]
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        # Output layer grads
        grads[3] = X_emb.T @ (grad_logits @ W2.T)  # Wait, need hidden activations
        # Recompute hidden for gradient
        hidden = X_emb @ W1 + b1
        hidden_relu = np.maximum(hidden, 0)
        # grad_W2 = hidden_relu.T @ grad_logits
        grads[3] = hidden_relu.T @ grad_logits
        grads[4] = grad_logits.sum(axis=0)
        # Backprop through ReLU
        grad_hidden = grad_logits @ W2.T
        grad_hidden *= (hidden > 0)
        grads[1] = X_emb.T @ grad_hidden + L2 * W1
        grads[2] = grad_hidden.sum(axis=0)
        # Embedding grads
        grad_emb_flat = grad_hidden @ W1.T  # [batch, d*E]
    else:
        W_out, b_out = params[1], params[2]
        grads[1] = X_emb.T @ grad_logits + L2 * W_out
        grads[2] = grad_logits.sum(axis=0)
        grad_emb_flat = grad_logits @ W_out.T
    # Reshape grad_emb_flat to [batch, d, E] and accumulate into embedding grad
    grad_emb = grad_emb_flat.reshape(batch, -1, params[0].shape[2])
    # Scatter add into embedding gradient
    # We need the original indices to know which embeddings were used.
    # Since we don't have them here, we'll compute embedding gradients in the training loop.
    return grads, grad_emb_flat

def accuracy(params, X, y, H, C):
    X_emb = X.reshape(X.shape[0], -1)
    logits = forward(params, X_emb, H)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(rng, X_train, y_train, X_val, y_val, d, E, H, C):
    n_train = X_train.shape[0]
    # Convert training data to indices for embedding lookup
    # X_train is [n, d] of uint8
    params = init_params(rng, d, E, H, C)
    emb = params[0]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for _ in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            xb = X_train[idx]  # [B, d]
            yb = y_train[idx]
            # Embedding lookup: [B, d, E]
            xb_emb = emb[xb]  # shape [B, d, E]
            xb_flat = xb_emb.reshape(BATCH, -1)  # [B, d*E]
            # Forward + loss grad
            logits = forward(params, xb_flat, H)
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            # Gradients for non-embedding params
            grads = [np.zeros_like(p) for p in params]
            if H:
                W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
                hidden = xb_flat @ W1 + b1
                hidden_relu = np.maximum(hidden, 0)
                grads[3] = hidden_relu.T @ grad_logits
                grads[4] = grad_logits.sum(axis=0)
                grad_hidden = grad_logits @ W2.T
                grad_hidden *= (hidden > 0)
                grads[1] = xb_flat.T @ grad_hidden + L2 * W1
                grads[2] = grad_hidden.sum(axis=0)
                grad_emb_flat = grad_hidden @ W1.T
            else:
                W_out, b_out = params[1], params[2]
                grads[1] = xb_flat.T @ grad_logits + L2 * W_out
                grads[2] = grad_logits.sum(axis=0)
                grad_emb_flat = grad_logits @ W_out.T
            # Embedding gradient: scatter add
            grad_emb = grad_emb_flat.reshape(len(yb), d, E)
            # Efficient scatter: for each position j, accumulate grad_emb[:, j, :] into emb[xb[:, j]]
            for j in range(d):
                np.add.at(grads[0], xb[:, j], grad_emb[:, j])
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Validation accuracy
    X_val_emb = emb[X_val].reshape(X_val.shape[0], -1)
    val_acc = accuracy(params, X_val_emb, y_val, H, C)
    return params, val_acc

def save_weights(params, d, E, H, C, path):
    magic = 0x454D4245  # 'EMBE'
    emb = params[0]
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        out = struct.pack("<4i", magic, d, E, H, C)
        out += emb.astype("<f4").tobytes()
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    else:
        W_out, b_out = params[1], params[2]
        out = struct.pack("<4i", magic, d, E, 0, C)
        out += emb.astype("<f4").tobytes()
        out += W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(path, "wb").write(out)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_E = best_H = None
    for E in EMBED_DIMS:
        for H in HIDDEN_SIZES:
            print(f"Trying E={E}, H={H}", file=sys.stderr)
            params, val_acc = train_model(rng, X_train, y_train, X_val, y_val, d, E, H, C)
            print(f"  val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_acc:
                best_acc = val_acc
                best_params = params
                best_E, best_H = E, H
    print(f"Best: E={best_E}, H={best_H}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best config
    rng = np.random.default_rng(SEED)
    final_params, _ = train_model(rng, X, y, X_val, y_val, d, best_E, best_H, C)
    save_weights(final_params, d, best_E, best_H, C, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long emb_size = (long)d * 256 * E;
    long expected;
    if (H) {
        expected = 16 + 4L * (emb_size + (long)d * E * H + H + (long)H * C + C);
    } else {
        expected = 16 + 4L * (emb_size + (long)d * E * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(wb + 16);
    const float *W1, *b1, *W2, *b2, *W_out, *b_out;
    if (H) {
        W1 = emb + emb_size;
        b1 = W1 + (long)d * E * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        W_out = emb + emb_size;
        b_out = W_out + (long)d * E * C;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, sizeof(float) * E);
        }
        if (H) {
            // Hidden layer: ReLU(emb_concat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int k = 0; k < d * E; k++) sum += emb_concat[k] * W1[(long)k * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // Linear output
            for (int c = 0; c < C; c++) {
                float sum = b_out[c];
                for (int k = 0; k < d * E; k++) sum += emb_concat[k] * W_out[(long)k * C + c];
                logits[c] = sum;
            }
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```