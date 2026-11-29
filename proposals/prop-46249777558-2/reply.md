```hypothesis
Family: label-emb-mlp. Uses shared byte embeddings (256 x D) plus positional embeddings (16 x D) summed per context, then one ReLU hidden layer (H) to 65 classes. This captures position-sensitive interactions with far fewer parameters than one-hot MLP, and the embedding lookup is cache-friendly. Hyperparameters (D, H, LR, L2, epochs) are chosen on the last 20% of train.in (tuning split) then retrained on all data. Expected to beat label-linear (0.3375) on dev accuracy while keeping inference cost under ~2x label-linear. Failure: dev accuracy ≤ 0.3375 or instructions/item > 15000.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed seed for reproducibility
SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"D": 32, "H": 64, "LR": 1e-3, "L2": 1e-4, "EPOCHS": 20},
    {"D": 32, "H": 128, "LR": 1e-3, "L2": 1e-4, "EPOCHS": 20},
    {"D": 64, "H": 64, "LR": 1e-3, "L2": 1e-4, "EPOCHS": 20},
    {"D": 64, "H": 128, "LR": 1e-3, "L2": 1e-4, "EPOCHS": 20},
    {"D": 32, "H": 64, "LR": 3e-3, "L2": 1e-3, "EPOCHS": 30},
    {"D": 64, "H": 128, "LR": 3e-3, "L2": 1e-3, "EPOCHS": 30},
]
BATCH = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, D, H, C, rng):
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    P = (rng.uniform(-1, 1, (d, D)) * math.sqrt(6.0 / d)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return [E, P, W1, b1, W2, b2]

def forward(X, params):
    E, P, W1, b1, W2, b2 = params
    d = X.shape[1]
    N = X.shape[0]
    # Sum embeddings + positional embeddings
    h = np.zeros((N, E.shape[1]), dtype=np.float32)
    for j in range(d):
        h += E[X[:, j]] + P[j]
    # Hidden layer
    h = h @ W1 + b1
    np.maximum(h, 0, out=h)  # ReLU in-place
    # Output layer
    logits = h @ W2 + b2
    return logits, h  # return h for backward

def loss_and_grad(X, y, params, L2):
    E, P, W1, b1, W2, b2 = params
    N = X.shape[0]
    d = X.shape[1]
    logits, h = forward(X, params)
    # Softmax + cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y]).mean()
    # L2 regularization
    for p in params:
        loss += 0.5 * L2 * (p * p).sum()
    # Gradient of loss w.r.t logits
    grad_logits = probs.copy()
    grad_logits[np.arange(N), y] -= 1.0
    grad_logits /= N
    # Backprop
    grad_W2 = h.T @ grad_logits + L2 * W2
    grad_b2 = grad_logits.sum(axis=0) + L2 * b2
    grad_h = grad_logits @ W2.T
    grad_h[h == 0] = 0.0  # ReLU derivative
    grad_W1 = np.zeros_like(W1)
    grad_b1 = np.zeros_like(b1)
    grad_E = np.zeros_like(E)
    grad_P = np.zeros_like(P)
    # For each position, accumulate gradients
    for j in range(d):
        xj = X[:, j]
        # Gradient w.r.t sum of embeddings
        grad_sum = grad_h  # (N, D)
        # Gradient w.r.t W1 and b1
        # We need the input to hidden layer: sum_emb = h_before_relu? Actually h_before_relu = sum_emb @ W1 + b1
        # But we have h after ReLU. We need the sum_emb for each example.
        # We can recompute sum_emb or store it. Let's recompute sum_emb for each position? That's inefficient.
        # Instead, we can compute sum_emb once in forward and return it. Let's modify forward to return sum_emb.
    # We'll change forward to return sum_emb, h, logits.
    # For simplicity, we'll recompute sum_emb here (d=16, N up to 24000, D up to 64 -> 16*24000*64 = 24M ops, acceptable).
    sum_emb = np.zeros((N, E.shape[1]), dtype=np.float32)
    for j in range(d):
        sum_emb += E[X[:, j]] + P[j]
    grad_W1 = sum_emb.T @ grad_h + L2 * W1
    grad_b1 = grad_h.sum(axis=0) + L2 * b1
    # Gradient w.r.t sum_emb
    grad_sum_emb = grad_h @ W1.T  # (N, D)
    # Now distribute to E and P
    for j in range(d):
        xj = X[:, j]
        # For each example, add grad_sum_emb[i] to E[xj[i]] and P[j]
        # We can use np.add.at for E
        np.add.at(grad_E, xj, grad_sum_emb)
        grad_P[j] += grad_sum_emb.sum(axis=0)
    grad_E += L2 * E
    grad_P += L2 * P
    return loss, [grad_E, grad_P, grad_W1, grad_b1, grad_W2, grad_b2]

def accuracy(X, y, params):
    logits, _ = forward(X, params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, D, H, LR, L2, epochs, seed):
    rng = np.random.default_rng(seed)
    N, d = X.shape
    C = 65
    params = init_params(d, D, H, C, rng)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb, params, L2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # Split: last 20% for tuning
    n = len(X)
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for cfg in GRID:
        params = train_model(train_X, train_y, cfg["D"], cfg["H"], cfg["LR"], cfg["L2"], cfg["EPOCHS"], SEED)
        acc = accuracy(val_X, val_y, params)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config (double epochs)
    final_epochs = best_cfg["EPOCHS"] * 2
    final_params = train_model(X, y, best_cfg["D"], best_cfg["H"], best_cfg["LR"], best_cfg["L2"], final_epochs, SEED)

    # Save weights
    E, P, W1, b1, W2, b2 = final_params
    d, D, H = E.shape[1], E.shape[1], W1.shape[1]  # D = E.shape[1], H = W1.shape[1]
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected floats: E[256*D] + P[d*D] + W1[D*H] + b1[H] + W2[H*C] + b2[C]
    long expected_floats = 256L * D + d * D + D * H + H + H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *E = ptr; ptr += 256 * D;
    const float *P = ptr; ptr += d * D;
    const float *W1 = ptr; ptr += D * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // sum_emb = 0
        for (int j = 0; j < D; j++) sum_emb[j] = 0.0f;
        // Add embeddings and positional embeddings
        for (int j = 0; j < d; j++) {
            const float *e = E + (size_t)xi[j] * D;
            const float *p = P + (size_t)j * D;
            for (int v = 0; v < D; v++) sum_emb[v] += e[v] + p[v];
        }
        // Hidden layer: hidden = ReLU(sum_emb @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int v = 0; v < D; v++) acc += sum_emb[v] * W1[(size_t)v * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // Output layer: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = acc;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_emb); free(hidden); free(logits);
    return 0;
}
```