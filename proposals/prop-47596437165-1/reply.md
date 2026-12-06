```hypothesis
Family: label-sembed (shared embeddings + positional sum + optional hidden layer).
Why: TinyShakespeare is a character-level language task where byte identity matters more than position-specific one-hots. Sharing embeddings across the 16 context positions drastically reduces parameters (vs. label-linear's 16×256×W) and forces generalization across positions, while learned positional embeddings retain order information. Summing the 16 (token+pos) vectors yields a fixed-size context representation that a tiny MLP (or linear layer) can map to 65 classes. This architecture is similar to a shallow CBOW with positional encodings and should surpass n-gram smoothing by capturing distributed similarities.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-kn's ~130k Ir/item.
```

```python
"""label-sembed: shared byte embeddings + positional embeddings -> sum -> [ReLU hidden] -> linear.
train.py  card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameter grid searched on the tuning split (last 20% of train.in)
GRID = [
    {"E": 32, "H": 0},
    {"E": 64, "H": 0},
    {"E": 64, "H": 32},
    {"E": 128, "H": 0},
    {"E": 128, "H": 64},
]
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 20
TUNE_EPOCHS = 5  # quick epochs for grid search
FINAL_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(E, H, C, rng):
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos = (rng.uniform(-1, 1, (16, E)) * math.sqrt(6.0 / 16)).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, pos, W1, b1, W2, b2]
    else:
        Wout = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        bout = np.zeros(C, np.float32)
        params = [emb, pos, Wout, bout]
    return params

def forward(X, params, H):
    """X: (N,16) uint8. Returns logits (N,C)."""
    N = X.shape[0]
    emb, pos = params[0], params[1]
    acc = np.zeros((N, emb.shape[1]), np.float32)
    for j in range(16):
        acc += emb[X[:, j]] + pos[j]
    if H:
        W1, b1, W2, b2 = params[2], params[3], params[4], params[5]
        h = np.maximum(acc @ W1 + b1, 0)
        return h @ W2 + b2
    else:
        Wout, bout = params[2], params[3]
        return acc @ Wout + bout

def loss_grad(logits, y):
    """Cross-entropy gradient w.r.t logits."""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def backward(X, y, params, H, grad_logits):
    """Compute gradients for all params."""
    N = X.shape[0]
    emb, pos = params[0], params[1]
    # gradient w.r.t acc (summed representation)
    if H:
        W1, b1, W2, b2 = params[2], params[3], params[4], params[5]
        grad_h = grad_logits @ W2.T
        # ReLU derivative
        acc = np.zeros((N, emb.shape[1]), np.float32)
        for j in range(16):
            acc += emb[X[:, j]] + pos[j]
        h_pre = acc @ W1 + b1
        grad_h[h_pre <= 0] = 0
        grad_W1 = acc.T @ grad_h
        grad_b1 = grad_h.sum(0)
        grad_W2 = np.maximum(acc @ W1 + b1, 0).T @ grad_logits
        grad_b2 = grad_logits.sum(0)
        grad_acc = grad_h @ W1.T
    else:
        Wout, bout = params[2], params[3]
        grad_Wout = np.zeros_like(Wout)
        grad_bout = grad_logits.sum(0)
        grad_acc = grad_logits @ Wout.T
        # We'll accumulate grad_Wout per position below
        grad_W1 = grad_b1 = grad_W2 = grad_b2 = None

    # Gradients for embeddings and positional embeddings
    grad_emb = np.zeros_like(emb)
    grad_pos = np.zeros_like(pos)
    for j in range(16):
        # each example contributes grad_acc[i] to emb[X[i,j]] and pos[j]
        np.add.at(grad_emb, X[:, j], grad_acc)
        grad_pos[j] += grad_acc.sum(0)
        if not H:
            # grad_Wout: for each example, outer product of (emb[x]+pos[j]) and grad_logits
            # but we can accumulate via: (emb[x]+pos[j])^T @ grad_logits
            # Since we sum over positions, we do it per position:
            batch_vecs = emb[X[:, j]] + pos[j]  # (N, E)
            grad_Wout += batch_vecs.T @ grad_logits

    if H:
        return [grad_emb, grad_pos, grad_W1, grad_b1, grad_W2, grad_b2]
    else:
        return [grad_emb, grad_pos, grad_Wout, grad_bout]

def adam_step(params, grads, state, t, lr=LR, l2=L2):
    for i, (p, g) in enumerate(zip(params, grads)):
        if p is None: continue
        g = g + l2 * p
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(X, y, params, H):
    logits = forward(X, params, H)
    pred = logits.argmax(1)
    return (pred == y).mean()

def train_loop(X, y, params, H, epochs, rng):
    n = X.shape[0]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = forward(xb, params, H)
            grad_logits = loss_grad(logits, yb)
            grads = backward(xb, yb, params, H, grad_logits)
            t += 1
            adam_step(params, grads, state, t)
    return params

def pack_weights(params, d, H, C):
    """Serialize to bytes: magic, d, E, H, C, then float32 arrays in order."""
    E = params[0].shape[1]
    magic = 0x53454D42  # "SEMB"
    out = struct.pack("<5i", magic, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split = last 20%
    n_tune = n // 5
    train_X, train_y = X[:-n_tune], y[:-n_tune]
    tune_X, tune_y = X[-n_tune:], y[-n_tune:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_H, best_E = -1, None, 0, 0
    for cfg in GRID:
        E, H = cfg["E"], cfg["H"]
        params = init_params(E, H, C, rng)
        params = train_loop(train_X, train_y, params, H, TUNE_EPOCHS, rng)
        acc = accuracy(tune_X, tune_y, params, H)
        if acc > best_acc:
            best_acc, best_params, best_H, best_E = acc, params, H, E
            print(f"New best: E={E} H={H} acc={acc:.4f}", file=sys.stderr)

    # Retrain on full data
    rng = np.random.default_rng(SEED)  # reset for reproducibility
    params = init_params(best_E, best_H, C, rng)
    params = train_loop(X, y, params, best_H, FINAL_EPOCHS, rng)
    blob = pack_weights(params, d, best_H, C)
    open(sys.argv[4], "wb").write(blob)
    print(f"Final: E={best_E} H={best_H} size={len(blob)}", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-sembed inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x53454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], E = (int)hd[2], H = (int)hd[3], C = (int)hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0 || C > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    size_t expected = 20;
    expected += 256 * E;          // emb
    expected += 16 * E;           // pos
    if (H) {
        expected += E * H;        // W1
        expected += H;            // b1
        expected += H * C;        // W2
        expected += C;            // b2
    } else {
        expected += E * C;        // Wout
        expected += C;            // bout
    }
    if (nw != (long)expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *pos_emb = p; p += 16 * E;
    const float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL;
    const float *Wout = NULL, *bout = NULL;
    if (H) {
        W1 = p; p += E * H;
        b1 = p; p += H;
        W2 = p; p += H * C;
        b2 = p;
    } else {
        Wout = p; p += E * C;
        bout = p;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc = sum_j (emb[xi[j]] + pos_emb[j])
        memset(acc, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            const float *pe = pos_emb + j * E;
            for (int k = 0; k < E; k++) acc[k] += e[k] + pe[k];
        }

        if (H) {
            // hidden = ReLU(acc @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int k = 0; k < E; k++) sum += acc[k] * W1[k * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = acc @ Wout + bout
            for (int c = 0; c < C; c++) {
                float sum = bout[c];
                for (int k = 0; k < E; k++) sum += acc[k] * Wout[k * C + c];
                logits[c] = sum;
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```