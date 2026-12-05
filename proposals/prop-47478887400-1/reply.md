```hypothesis
Family: label-embed-mlp (feedforward neural language model with character embeddings and one ReLU hidden layer).
Why: Kneser-Ney excels at n-gram statistics but cannot share strength across similar characters. Learned embeddings capture character similarities (e.g., vowels, consonants) and the hidden layer models non-linear interactions across the 16-byte context. This architecture (Bengio et al. 2003) is known to beat smoothed n-grams on small character-level tasks.
Failure signal: If dev accuracy ≤ 0.5157 or inference cost ≥ label-kn, the hypothesis is not supported.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 50
L2 = 1e-4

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

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_model(X, y, X_tune, y_tune, E, H, lr, C, rng):
    d = X.shape[1]  # 16
    # embeddings: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # W1: (d*E) x H
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    best_tune_acc = -1.0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            # embeddings: (BATCH, d, E)
            emb_x = emb[xb]  # (BATCH, d, E)
            flat = emb_x.reshape(BATCH, -1)  # (BATCH, d*E)
            hidden = flat @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2
            # softmax cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)  # (BATCH, C)
            # backprop
            grad_W2 = hidden_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = flat.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            # embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)
            grad_flat = grad_hidden @ W1.T  # (BATCH, d*E)
            grad_emb_x = grad_flat.reshape(BATCH, d, E)
            for j in range(d):
                np.add.at(grad_emb, xb[:, j], grad_emb_x[:, j, :])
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
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # evaluate on tune
        emb_tune = emb[X_tune]
        flat_tune = emb_tune.reshape(X_tune.shape[0], -1)
        hidden_tune = flat_tune @ W1 + b1
        hidden_relu_tune = np.maximum(hidden_tune, 0)
        logits_tune = hidden_relu_tune @ W2 + b2
        tune_acc = accuracy(logits_tune, y_tune)
        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            best_params = [p.copy() for p in params]
    return best_params, best_tune_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)
    X_train, y_train, X_tune, y_tune = split_train_tune(X, y)

    # Hyperparameter grid
    grid = [
        (16, 64, 0.001),
        (16, 64, 0.003),
        (16, 128, 0.001),
        (16, 128, 0.003),
        (32, 64, 0.001),
        (32, 64, 0.003),
        (32, 128, 0.001),
        (32, 128, 0.003),
    ]
    best_overall = None
    best_acc = -1.0
    best_cfg = None

    for E, H, lr in grid:
        rng_cfg = np.random.default_rng(SEED + E * 1000 + H * 10 + int(lr * 10000))
        params, tune_acc = train_model(X_train, y_train, X_tune, y_tune, E, H, lr, C, rng_cfg)
        if tune_acc > best_acc:
            best_acc = tune_acc
            best_overall = params
            best_cfg = (E, H, lr)
        print(f"E={E} H={H} lr={lr} tune_acc={tune_acc:.4f}", file=sys.stderr)

    print(f"Best config: E={best_cfg[0]} H={best_cfg[1]} lr={best_cfg[2]} acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    E, H, lr = best_cfg
    rng_full = np.random.default_rng(SEED + 9999)
    params_full, _ = train_model(X, y, X_tune, y_tune, E, H, lr, C, rng_full)  # tune not used but function expects it
    emb, W1, b1, W2, b2 = params_full

    # Write weights.bin
    # Format: magic, d, E, H, C, then embeddings (256*E), W1 (d*E*H), b1 (H), W2 (H*C), b2 (C) all float32 little-endian
    magic = 0x454D4C50  # "PEML"
    out = struct.pack("<5i", magic, d, E, H, C)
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
    if (nw < 20 || hd[0] != 0x454D4C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (256L * E + d * E * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256 * E;
    const float *b1 = W1 + d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int ee = 0; ee < E; ee++) sum += e[ee] * W1[(j * E + ee) * H + h];
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            for (int c = 0; c < C; c++) logits[c] += hv * W2[h * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```