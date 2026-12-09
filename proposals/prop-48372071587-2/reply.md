```hypothesis
We propose "label-embmlp": per-feature embeddings for all 14 byte columns (treating ordinal as categorical) followed by a one-hidden-layer ReLU MLP. This reduces input dimensionality vs. one-hot (label-linear) and captures interactions more efficiently. On Adult's mixed ordinal/categorical data, embeddings should learn category similarities and beat label-linear's 0.8524 dev accuracy with comparable inference cost. Failure: dev accuracy ≤ 0.8524 or inference cost (Ir/item) > 2× label-linear.
```

```python
"""label-embmlp: per-feature embeddings + 1-hidden-layer MLP for tabular byte features.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
EMBED_SIZES = [4, 8]
HIDDEN_SIZES = [16, 32, 64]
LRS = [1e-3, 3e-3]
L2S = [1e-4, 1e-5]
MAX_EPOCHS = 50
BATCH = 64
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]

def train_model(X_tr, y_tr, X_te, y_te, d, E, H, C, lr, l2, max_epochs, batch, seed):
    rng = np.random.default_rng(seed)
    # Embeddings: [d, 256, E]
    Emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    # MLP: input d*E -> H -> C
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_acc = -1.0
    best_params = None
    wait = 0
    n_tr = X_tr.shape[0]
    for epoch in range(max_epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, batch):
            idx = order[s:s + batch]
            xb, yb = X_tr[idx], y_tr[idx]
            # Forward
            # Embedding lookup: [batch, d, E]
            emb_x = Emb[xb]  # numpy advanced indexing: (batch, d, E)
            flat = emb_x.reshape(len(yb), -1)  # (batch, d*E)
            h = flat @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # Backprop
            grad_W2 = h_relu.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = flat.T @ grad_h + l2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradients
            grad_flat = grad_h @ W1.T  # (batch, d*E)
            grad_emb = grad_flat.reshape(len(yb), d, E)
            grad_Emb = np.zeros_like(Emb)
            np.add.at(grad_Emb, xb, grad_emb)
            grad_Emb += l2 * Emb
            grads = [grad_Emb, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Evaluate on tuning split
        emb_te = Emb[X_te].reshape(len(y_te), -1)
        h_te = np.maximum(emb_te @ W1 + b1, 0)
        logits_te = h_te @ W2 + b2
        preds = logits_te.argmax(axis=1)
        acc = (preds == y_te).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return best_params, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # Split train / tune (last 20%)
    X_tr, y_tr, X_te, y_te = split_train_tune(X, y, 0.2)
    best_overall = None
    best_acc = -1.0
    best_cfg = None
    # Grid search on tuning split
    for E in EMBED_SIZES:
        for H in HIDDEN_SIZES:
            for lr in LRS:
                for l2 in L2S:
                    params, acc = train_model(X_tr, y_tr, X_te, y_te, d, E, H, C, lr, l2, MAX_EPOCHS, BATCH, SEED)
                    if acc > best_acc:
                        best_acc = acc
                        best_overall = params
                        best_cfg = (E, H, lr, l2)
    print(f"Best tuning config: E={best_cfg[0]}, H={best_cfg[1]}, lr={best_cfg[2]}, l2={best_cfg[3]}, acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full training set with best config
    E, H, lr, l2 = best_cfg
    final_params, _ = train_model(X, y, X[:1], y[:1], d, E, H, C, lr, l2, MAX_EPOCHS, BATCH, SEED)
    Emb, W1, b1, W2, b2 = final_params
    # Write weights.bin
    # Format: magic, d, E, H, C (int32), then Emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] all float32 little-endian
    magic = 0x454D424D  # 'EMBM'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += Emb.astype("<f4").tobytes()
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
 * Input record: d bytes (d=14). Output: 1 byte class index.
 * Weights format: magic(0x454D424D), d, E, H, C (int32),
 *   Emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (float32 LE). */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || E <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = Emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, sizeof(float) * E);
        }
        // Hidden layer: ReLU(emb_concat * W1 + b1)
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
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```