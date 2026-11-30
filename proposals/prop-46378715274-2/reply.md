```hypothesis
Family: label-embedmlp — a shallow MLP with per-position character embeddings.
Why: The linear model treats each of the 16 context positions as independent one-hot vectors (4096 features). A small embedding layer (e.g., 16 dims per position) reduces dimensionality and lets the hidden layer learn interactions between nearby characters, which is crucial for language modeling. The model stays tiny (≈80k parameters) so inference cost remains low.
Failure signal: If dev accuracy does not exceed label-linear's 0.3375, or if Ir/item grows beyond ~10k, the added complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2 = 3e-3, 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid for tuning split
EMBED_DIMS = [8, 16, 32]
HIDDEN_SIZES = [32, 64, 128]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(pred, true):
    return (pred == true).mean()


def train_model(X, y, d, C, E, H, rng, epochs, batch_size, lr, l2):
    n = X.shape[0]
    # Embeddings: [d, 256, E]
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)
    # W1: [d*E, H], b1: [H]
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: [H, C], b2: [C]
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x_idx):
        # x_idx: [batch, d] uint8
        batch = x_idx.shape[0]
        # Embedding lookup: [batch, d, E]
        x_emb = emb[x_idx.reshape(-1)].reshape(batch, d, E)
        x_cat = x_emb.reshape(batch, d * E)
        # Hidden
        h = x_cat @ W1 + b1
        h = np.maximum(h, 0)
        # Output
        out = h @ W2 + b2
        return out, h, x_cat

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            xi, yi = X[idx], y[idx]
            logits, h, x_cat = forward(xi)
            g = softmax_grad(logits, yi)

            # Backprop
            gW2 = h.T @ g
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh *= (h > 0)
            gW1 = x_cat.T @ gh
            gb1 = gh.sum(0)
            # Embedding gradients
            g_emb = np.zeros_like(emb)
            g_x_cat = gh @ W1.T  # [batch, d*E]
            g_x_emb = g_x_cat.reshape(batch, d, E)
            # scatter add
            flat_idx = xi.reshape(-1)
            np.add.at(g_emb, flat_idx, g_x_emb.reshape(-1, E))
            g_emb += l2 * emb

            grads = [g_emb, gW1 + l2 * W1, gb1, gW2 + l2 * W2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def predict(X, params):
    emb, W1, b1, W2, b2 = params
    d, E = emb.shape[0], emb.shape[2]
    n = X.shape[0]
    # Embedding lookup
    x_emb = emb[X.reshape(-1)].reshape(n, d, E)
    x_cat = x_emb.reshape(n, d * E)
    h = x_cat @ W1 + b1
    h = np.maximum(h, 0)
    logits = h @ W2 + b2
    return logits.argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n_total = len(X_all)
    n_tune = int(0.2 * n_total)
    n_train = n_total - n_tune

    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_tune, y_tune = X_all[n_train:], y_all[n_train:]

    rng = np.random.default_rng(SEED)

    best_acc = -1
    best_params = None
    best_cfg = None

    for E in EMBED_DIMS:
        for H in HIDDEN_SIZES:
            print(f"Trying E={E}, H={H}", file=sys.stderr)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
            params = train_model(X_train, y_train, d, C, E, H, rng, epochs, BATCH, LR, L2)
            pred = predict(X_tune, params)
            acc = accuracy(pred, y_tune)
            print(f"  tune acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_cfg = (E, H)

    print(f"Best config: E={best_cfg[0]}, H={best_cfg[1]}, acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_total))
    final_params = train_model(X_all, y_all, d, C, best_cfg[0], best_cfg[1], rng, epochs, BATCH, LR, L2)

    # Write weights
    emb, W1, b1, W2, b2 = final_params
    E, H = best_cfg
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 20L
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * W1[((long)j * E + v) * H + u];
                hidden[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) if (hidden[u] < 0.0f) hidden[u] = 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = hidden[u];
            for (int c = 0; c < C; c++) scores[c] += h * W2[(long)u * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden);
    free(scores);
    return 0;
}
```