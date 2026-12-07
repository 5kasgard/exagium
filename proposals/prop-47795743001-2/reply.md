```hypothesis
Family: label-embed. Learns a small embedding vector per feature value (size E), sums them, then applies a single ReLU hidden layer (size H) and a linear output. Embeddings capture interactions cheaply; the sum is linear in the number of features, so inference is fast. If dev accuracy does not exceed label-linear (0.8524) or cost exceeds label-mlp16 (2325 Ir/item), the approach fails.
```

```python
"""label-embed: embedding + one hidden layer for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses E,H on last 20% of train.in (file order),
then retrains on all data. Exports: magic 0x454D4244, d, E, H, C; embeddings[d][256][E];
W1[E][W], b1[W]; if H: W2[H][C], b2[C] (W = H or C)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split
E_GRID = [4, 8, 16]
H_GRID = [0, 8, 16, 32]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, E, H, epochs, batch, lr, l2, rng, C):
    n, d = X.shape
    # Initialize embeddings: d matrices of (256, E)
    emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in range(d)]
    W = H if H else C
    W1 = rng.normal(0, math.sqrt(2.0 / E), (E, W)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        params = [emb, W1, b1]
    # Adam state
    state = []
    for p in params:
        if isinstance(p, list):
            state.append([(np.zeros_like(e), np.zeros_like(e)) for e in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # Forward
            sum_emb = np.zeros((len(yb), E), np.float32)
            for j in range(d):
                sum_emb += emb[j][xb[:, j]]
            if H:
                h = np.maximum(sum_emb @ W1 + b1, 0)
                logits = h @ W2 + b2
            else:
                logits = sum_emb @ W1 + b1
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # Backward
            if H:
                grad_h = grad_logits @ W2.T
                grad_h *= (h > 0)
                grad_W2 = h.T @ grad_logits + l2 * W2
                grad_b2 = grad_logits.sum(0)
                grad_W1 = sum_emb.T @ grad_h + l2 * W1
                grad_b1 = grad_h.sum(0)
                grad_sum_emb = grad_h @ W1.T
            else:
                grad_W1 = sum_emb.T @ grad_logits + l2 * W1
                grad_b1 = grad_logits.sum(0)
                grad_sum_emb = grad_logits @ W1.T
            # Embedding gradients
            grad_emb = [np.zeros_like(e) for e in emb]
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_sum_emb)
            grads = [grad_emb, grad_W1, grad_b1]
            if H:
                grads += [grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if isinstance(p, list):
                    for pe, ge, (m, v) in zip(p, gr, state[i]):
                        m *= 0.9; m += 0.1 * ge
                        v *= 0.999; v += 0.001 * ge * ge
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        pe -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                else:
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def accuracy(X, y, params, C):
    n, d = X.shape
    emb, W1, b1 = params[0], params[1], params[2]
    if len(params) == 5:
        W2, b2 = params[3], params[4]
        H = W2.shape[0]
    else:
        H = 0
    correct = 0
    for i in range(n):
        sum_emb = np.zeros(W1.shape[0], np.float32)
        for j in range(d):
            sum_emb += emb[j][X[i, j]]
        if H:
            h = np.maximum(sum_emb @ W1 + b1, 0)
            logits = h @ W2 + b2
        else:
            logits = sum_emb @ W1 + b1
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    # Split: last 20% for tuning
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]
    rng = np.random.default_rng(SEED)
    # Determine epochs
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_X.shape[0]))
    best_acc = -1.0
    best_params = None
    best_E = best_H = None
    for E in E_GRID:
        for H in H_GRID:
            params = train_model(train_X, train_y, E, H, epochs, BATCH, LR, L2, rng, C)
            acc = accuracy(tune_X, tune_y, params, C)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_E, best_H = E, H
    # Retrain on all data with best hyperparameters
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params = train_model(X, y, best_E, best_H, epochs, BATCH, LR, L2, rng, C)
    # Write weights
    emb, W1, b1 = final_params[0], final_params[1], final_params[2]
    if len(final_params) == 5:
        W2, b2 = final_params[3], final_params[4]
        H = W2.shape[0]
    else:
        H = 0
    out = struct.pack("<5i", 0x454D4244, d, best_E, H, C)
    for e in emb:
        out += e.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices). Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d < 1 || E < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)d * 256 * E + (long)E * (H ? H : C) + (H ? H : C);
    if (H) expected += (long)H * C + C;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected * 4); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * (H ? H : C);
    const float *W2 = H ? b1 + (H ? H : C) : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int e = 0; e < E; e++) sum_emb[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) sum_emb[e] += eptr[e];
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float v = b1[h];
                for (int e = 0; e < E; e++) v += sum_emb[e] * W1[(long)e * H + h];
                hidden[h] = v > 0.0f ? v : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float v = b2[c];
                for (int h = 0; h < H; h++) v += hidden[h] * W2[(long)h * C + c];
                logits[c] = v;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float v = b1[c];
                for (int e = 0; e < E; e++) v += sum_emb[e] * W1[(long)e * C + c];
                logits[c] = v;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```