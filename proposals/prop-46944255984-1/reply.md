```hypothesis
Family: label-mlp2l-embed (two-hidden-layer MLP with position-specific embeddings).
Why it should beat label-kn: Character-level language modeling benefits from distributed representations that generalize across similar contexts, which n-grams cannot capture. A two-layer MLP with embeddings models high-order interactions between the 16 context positions while sharing statistical strength across characters. The fixed 16-byte context allows a purely feedforward architecture that is fast at inference.
Failure indication: dev accuracy ≤ 0.5157 (label-kn) or instructions per item > 200k.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture
E = 64          # embedding size per position
H1 = 128        # first hidden layer size
H2 = 128        # second hidden layer size
SEED = 1
BATCH = 64
MAX_EPOCHS_TUNE = 20
MAX_EPOCHS_FULL = 50
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2_CANDIDATES = [1e-4, 1e-5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x):
    return np.maximum(x, 0)

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)

def forward(params, X, y=None):
    emb, W1, b1, W2, b2, W3, b3 = params
    d, _, E = emb.shape
    n = X.shape[0]
    # Sum embeddings
    emb_sum = np.zeros((n, E), dtype=np.float32)
    for j in range(d):
        emb_sum += emb[j, X[:, j]]
    # First hidden layer
    h1 = relu(emb_sum @ W1 + b1)
    # Second hidden layer
    h2 = relu(h1 @ W2 + b2)
    # Output
    logits = h2 @ W3 + b3
    if y is not None:
        loss, grad_out = softmax_cross_entropy(logits, y)
        return loss, (emb_sum, h1, h2, logits, grad_out)
    return logits

def backward(params, caches, grad_out, X):
    emb, W1, b1, W2, b2, W3, b3 = params
    emb_sum, h1, h2, logits, _ = caches
    n = X.shape[0]
    d, _, E = emb.shape
    # Output layer gradients
    grad_W3 = h2.T @ grad_out
    grad_b3 = grad_out.sum(axis=0)
    grad_h2 = grad_out @ W3.T
    # Second hidden layer (ReLU)
    grad_h2_pre = grad_h2 * (h2 > 0)
    grad_W2 = h1.T @ grad_h2_pre
    grad_b2 = grad_h2_pre.sum(axis=0)
    grad_h1 = grad_h2_pre @ W2.T
    # First hidden layer (ReLU)
    grad_h1_pre = grad_h1 * (h1 > 0)
    grad_W1 = emb_sum.T @ grad_h1_pre
    grad_b1 = grad_h1_pre.sum(axis=0)
    grad_emb_sum = grad_h1_pre @ W1.T
    # Embedding gradients
    grad_emb = np.zeros_like(emb)
    for j in range(d):
        idx = X[:, j]
        np.add.at(grad_emb[j], idx, grad_emb_sum)
    # L2 regularization gradients (added later in update)
    return [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

def adam_step(params, grads, states, t, lr, l2):
    new_params = []
    new_states = []
    for p, g, (m, v) in zip(params, grads, states):
        g = g + l2 * p
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_states.append((m, v))
    return new_params, new_states

def init_params(d, C, rng):
    emb = rng.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)
    W1 = rng.uniform(-0.1, 0.1, (E, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.uniform(-0.1, 0.1, (H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.uniform(-0.1, 0.1, (H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return [emb, W1, b1, W2, b2, W3, b3]

def evaluate(params, X, y):
    logits = forward(params, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_loop(params, X, y, X_val, y_val, lr, l2, epochs):
    rng = np.random.default_rng(SEED)
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            t += 1
            loss, caches = forward(params, X[idx], y[idx])
            grad_out = caches[-1]
            grads = backward(params, caches[:-1], grad_out, X[idx])
            params, states = adam_step(params, grads, states, t, lr, l2)
        val_acc = evaluate(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_overall = -1
    best_hp = None
    best_params = None

    for lr in LR_CANDIDATES:
        for l2 in L2_CANDIDATES:
            params = init_params(d, C, rng)
            params_tuned, val_acc = train_loop(params, X_train, y_train, X_val, y_val, lr, l2, MAX_EPOCHS_TUNE)
            if val_acc > best_overall:
                best_overall = val_acc
                best_hp = (lr, l2)
                best_params = params_tuned

    # Retrain on full data with best hyperparameters
    lr, l2 = best_hp
    params_full = init_params(d, C, rng)
    params_final, _ = train_loop(params_full, X, y, X_val, y_val, lr, l2, MAX_EPOCHS_FULL)

    # Save weights
    emb, W1, b1, W2, b2, W3, b3 = params_final
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, E, H1, H2)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = 65;
    long expected = 20L + (long)d * 256 * E + (long)E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C;
    expected *= 4; // float32 bytes
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)d * 256 * E;
    const float *W1 = p; p += (long)E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(emb_sum, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int v = 0; v < E; v++) emb_sum[v] += e[v];
        }
        // First hidden layer
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < E; v++) sum += emb_sum[v] * W1[(long)v * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }
        // Second hidden layer
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v * H2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[(long)u * C + c];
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