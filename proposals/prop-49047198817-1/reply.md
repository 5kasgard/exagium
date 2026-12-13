```hypothesis
Family: label-embmlp. An embedding MLP with shared byte embeddings (dim=16) and positional embeddings, one ReLU hidden layer (size 64/128/256), trained with Adam+L2. Beats Kneser-Ney by learning distributed representations of context bytes. If validation accuracy on tuning split (last 20% of train) does not exceed 0.45 after grid search, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
EMBED_DIM = 16
HIDDEN_CHOICES = [64, 128, 256]
LR_CHOICES = [1e-3, 3e-3, 1e-2]
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 10
EPOCHS_FINAL = 50
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def forward(X, params, hidden_size):
    # X: (B, 16) uint8
    B = X.shape[0]
    E, P, W1, b1, W2, b2 = params
    # Embedding lookup + positional
    emb = E[X] + P[None, :, :]  # (B, 16, EMBED_DIM)
    flat = emb.reshape(B, -1)   # (B, 16*EMBED_DIM)
    h = flat @ W1 + b1
    h = np.maximum(h, 0, dtype=np.float32)
    logits = h @ W2 + b2
    return logits, h, flat

def backward(X, y, params, hidden_size, h, flat):
    B = X.shape[0]
    E, P, W1, b1, W2, b2 = params
    grad_logits = softmax_cross_entropy_grad(h @ W2 + b2, y)  # (B, C)
    grad_W2 = h.T @ grad_logits
    grad_b2 = grad_logits.sum(axis=0)
    grad_h = grad_logits @ W2.T
    grad_h[h <= 0] = 0.0
    grad_W1 = flat.T @ grad_h
    grad_b1 = grad_h.sum(axis=0)
    grad_flat = grad_h @ W1.T  # (B, 16*EMBED_DIM)
    grad_emb = grad_flat.reshape(B, 16, EMBED_DIM)
    grad_E = np.zeros_like(E)
    grad_P = np.zeros_like(P)
    for j in range(16):
        idx = X[:, j]
        np.add.at(grad_E, idx, grad_emb[:, j, :])
        grad_P[j] += grad_emb[:, j, :].sum(axis=0)
    return [grad_E, grad_P, grad_W1, grad_b1, grad_W2, grad_b2]

def train_loop(Xtr, ytr, Xval, yval, hidden_size, lr, epochs, rng, params_init=None):
    n = Xtr.shape[0]
    if params_init is None:
        E = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
        P = (rng.uniform(-1, 1, (16, EMBED_DIM)) * math.sqrt(6.0 / 16)).astype(np.float32)
        fan_in = 16 * EMBED_DIM
        W1 = (rng.uniform(-1, 1, (fan_in, hidden_size)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        b1 = np.zeros(hidden_size, np.float32)
        W2 = (rng.uniform(-1, 1, (hidden_size, 65)) * math.sqrt(6.0 / hidden_size)).astype(np.float32)
        b2 = np.zeros(65, np.float32)
    else:
        E, P, W1, b1, W2, b2 = [p.copy() for p in params_init]
    params = [E, P, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val = 0.0
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xtr[idx], ytr[idx]
            logits, h, flat = forward(Xb, params, hidden_size)
            grads = backward(Xb, yb, params, hidden_size, h, flat)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)
        # validation accuracy
        logits_val, _, _ = forward(Xval, params, hidden_size)
        pred = logits_val.argmax(axis=1)
        acc = (pred == yval).mean()
        if acc > best_val:
            best_val = acc
            best_params = [p.copy() for p in params]
    return best_val, best_params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * (1 - TUNE_FRAC))
    Xtr, ytr = X[:split], y[:split]
    Xval, yval = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_overall = 0.0
    best_hparams = None
    best_params = None
    for hidden in HIDDEN_CHOICES:
        for lr in LR_CHOICES:
            val_acc, params = train_loop(Xtr, ytr, Xval, yval, hidden, lr, EPOCHS_TUNE, rng)
            print(f"hidden={hidden}, lr={lr:.0e}, val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_overall:
                best_overall = val_acc
                best_hparams = (hidden, lr)
                best_params = params
    print(f"Best: hidden={best_hparams[0]}, lr={best_hparams[1]:.0e}, val_acc={best_overall:.4f}", file=sys.stderr)
    # Retrain on full data
    hidden, lr = best_hparams
    rng_final = np.random.default_rng(SEED + 1)
    _, final_params = train_loop(X, y, X[:1], y[:1], hidden, lr, EPOCHS_FINAL, rng_final, best_params)
    # Save weights
    E, P, W1, b1, W2, b2 = final_params
    magic = 0x454D424C  # 'EMBL'
    out = struct.pack("<5i", magic, d, EMBED_DIM, hidden, C)
    out += E.astype("<f4").tobytes()
    out += P.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int32_t)hd[1], embed_dim = (int32_t)hd[2], hidden = (int32_t)hd[3], C = (int32_t)hd[4];
    if (d != 16 || C != 65 || embed_dim != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 +
        256 * embed_dim * 4 +
        16 * embed_dim * 4 +
        (16 * embed_dim) * hidden * 4 +
        hidden * 4 +
        hidden * C * 4 +
        C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *P = E + 256 * embed_dim;
    const float *W1 = P + 16 * embed_dim;
    const float *b1 = W1 + (16 * embed_dim) * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(16 * embed_dim * sizeof(float));
    float *h = malloc(hidden * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding + positional
        for (int j = 0; j < 16; j++) {
            const float *e = E + xi[j] * embed_dim;
            const float *p = P + j * embed_dim;
            float *dst = emb + j * embed_dim;
            for (int k = 0; k < embed_dim; k++) dst[k] = e[k] + p[k];
        }
        // Hidden layer: ReLU(emb @ W1 + b1)
        for (int u = 0; u < hidden; u++) {
            float sum = b1[u];
            for (int v = 0; v < 16 * embed_dim; v++) sum += emb[v] * W1[v * hidden + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < hidden; u++) sum += h[u] * W2[u * C + c];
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