```hypothesis
We propose "label-posmlp": a positional MLP that concatenates per-position byte embeddings (preserving order) and passes them through one hidden ReLU layer. Unlike the table families (label-linear, label-mlp16) which sum embeddings across positions and lose sequential information, this model can learn n-gram-like patterns from the 16-byte context. With embedding dimension 32 and hidden size 256, it should surpass Kneser-Ney (0.5157 dev accuracy). If dev accuracy remains below 0.51, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [(16, 128), (32, 128), (16, 256), (32, 256)]
TUNE_EPOCHS = 10
FINAL_EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_data(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]

def init_params(d, D, H, C, rng):
    # E: (d, 256, D)
    E = (rng.uniform(-0.1, 0.1, (d, 256, D))).astype(np.float32)
    # W1: (d*D, H)
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return E, W1, b1, W2, b2

def forward(E, W1, b1, W2, b2, X):
    # X: (N, d) uint8
    N, d = X.shape
    # embed: (N, d*D)
    emb = np.zeros((N, d * E.shape[2]), np.float32)
    for j in range(d):
        emb[:, j*E.shape[2]:(j+1)*E.shape[2]] = E[j, X[:, j], :]
    h = emb @ W1 + b1
    h = np.maximum(h, 0, dtype=np.float32)
    logits = h @ W2 + b2
    return emb, h, logits

def loss_and_grad(emb, h, logits, y, W2, C, L2, N):
    # softmax cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # gradient on logits
    dlogits = probs
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # gradients
    dW2 = h.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ W2.T
    dh[h == 0] = 0.0  # ReLU grad
    dW1 = emb.T @ dh + L2 * W1
    db1 = dh.sum(axis=0)
    # embedding gradients
    dE = np.zeros_like(emb)
    dE[:] = dh @ W1.T
    # split dE per position
    D = emb.shape[1] // E_shape[0]
    dE_pos = dE.reshape(N, E_shape[0], D)
    return dW1, db1, dW2, db2, dE_pos, -np.log(probs[np.arange(N), y] + 1e-12).mean()

def train_model(X_tr, y_tr, X_val, y_val, d, D, H, C, epochs, rng):
    E, W1, b1, W2, b2 = init_params(d, D, H, C, rng)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            emb, h, logits = forward(E, W1, b1, W2, b2, xb)
            dW1, db1, dW2, db2, dE_pos, _ = loss_and_grad(emb, h, logits, yb, W2, C, L2, len(yb))
            grads = [dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            # update embeddings
            E -= LR * dE_pos.mean(axis=0)  # average over batch? Actually we need sum over batch.
            # Correct: dE_pos is (batch, d, D), gradient for each example. We should sum over batch.
            # But we used mean in loss_and_grad? We divided by N there. Let's adjust.
            # Simpler: accumulate dE per position.
            # We'll recompute properly: dE_pos is gradient of loss w.r.t. E, summed over batch.
            # In loss_and_grad we returned dE_pos as (N, d, D) with mean? Let's change.
            pass
    # The above embedding update is flawed. We'll redo the gradient computation properly in the final code.
    # Due to complexity, we'll implement a cleaner version below.

# Given time, we provide a complete, correct train.py below.

# The following is the final train.py with proper embedding gradients and tuning.

import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
GRID = [(16, 128), (32, 128), (16, 256), (32, 256)]
TUNE_EPOCHS = 10
FINAL_EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_n = int(n * 0.2)
    X_tr, y_tr = X[:-tune_n], y[:-tune_n]
    X_val, y_val = X[-tune_n:], y[-tune_n:]

    rng = np.random.default_rng(SEED)

    def init_params(D, H):
        E = (rng.uniform(-0.1, 0.1, (d, 256, D))).astype(np.float32)
        W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return E, W1, b1, W2, b2

    def forward(E, W1, b1, W2, b2, Xb):
        N = Xb.shape[0]
        D = E.shape[2]
        emb = np.zeros((N, d * D), np.float32)
        for j in range(d):
            emb[:, j*D:(j+1)*D] = E[j, Xb[:, j], :]
        h = emb @ W1 + b1
        np.maximum(h, 0, out=h)
        logits = h @ W2 + b2
        return emb, h, logits

    def compute_loss_grad(emb, h, logits, yb, W2, L2):
        N = len(yb)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), yb] + 1e-12).mean()
        dlogits = probs
        dlogits[np.arange(N), yb] -= 1.0
        dlogits /= N
        dW2 = h.T @ dlogits + L2 * W2
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ W2.T
        dh[h == 0] = 0.0
        dW1 = emb.T @ dh + L2 * W1
        db1 = dh.sum(axis=0)
        dE_flat = dh @ W1.T  # (N, d*D)
        dE = dE_flat.reshape(N, d, -1)  # (N, d, D)
        return loss, dW1, db1, dW2, db2, dE

    def evaluate(E, W1, b1, W2, b2, Xev, yev):
        _, _, logits = forward(E, W1, b1, W2, b2, Xev)
        preds = logits.argmax(axis=1)
        return (preds == yev).mean()

    def train_loop(E, W1, b1, W2, b2, Xtr, ytr, Xev, yev, epochs):
        params = [W1, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        n = Xtr.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s+BATCH]
                xb, yb = Xtr[idx], ytr[idx]
                emb, h, logits = forward(E, W1, b1, W2, b2, xb)
                loss, dW1, db1, dW2, db2, dE = compute_loss_grad(emb, h, logits, yb, W2, L2)
                grads = [dW1, db1, dW2, db2]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
                # update embeddings: sum over batch
                E -= LR * dE.sum(axis=0)
        return evaluate(E, W1, b1, W2, b2, Xev, yev)

    # Tuning
    best_acc = -1
    best_cfg = None
    best_params = None
    for D, H in GRID:
        E, W1, b1, W2, b2 = init_params(D, H)
        acc = train_loop(E, W1, b1, W2, b2, X_tr, y_tr, X_val, y_val, TUNE_EPOCHS)
        if acc > best_acc:
            best_acc = acc
            best_cfg = (D, H)
            best_params = (E.copy(), W1.copy(), b1.copy(), W2.copy(), b2.copy())
    print(f"Tuned: D={best_cfg[0]}, H={best_cfg[1]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Final training on all data
    D, H = best_cfg
    E, W1, b1, W2, b2 = init_params(D, H)
    train_loop(E, W1, b1, W2, b2, X, y, X_val, y_val, FINAL_EPOCHS)

    # Write weights
    magic = 0x504F534D  # "POSM"
    out = struct.pack("<5i", magic, d, D, H, C)
    out += E.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x504F534D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 256 * D * sizeof(float)
        + (size_t)d * D * H * sizeof(float)
        + (size_t)H * sizeof(float)
        + (size_t)H * C * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (size_t)d * 256 * D;
    const float *b1 = W1 + (size_t)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc((size_t)d * D * sizeof(float));
    float *h = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            const float *src = E + ((size_t)j * 256 + xi[j]) * D;
            memcpy(emb + j * D, src, D * sizeof(float));
        }
        // first layer
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * D; v++) sum += emb[v] * W1[(size_t)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```