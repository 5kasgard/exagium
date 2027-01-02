```hypothesis
Family: label-embmlp (embedding MLP for tabular data). Treats all 14 features as categorical with 256 possible values, learns per-feature embeddings (dim E), concatenates them, and passes through a one-hidden-layer ReLU MLP (size H) to 2 output classes. This captures non-linear feature interactions better than linear models and is faster than GBDT at inference. Hyperparameters (E, H, lr, epochs) are chosen on the last 20% of train.in. Failure mode: if embeddings overfit or the best E/H still underfits, dev accuracy will not exceed label-gbdt's 0.8664.
```
```python
"""label-embmlp: Embedding MLP for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
All features treated as categorical (0..255). Learns embedding per feature (dim E),
concatenates, one hidden ReLU layer (size H), output 2 classes.
Hyperparameters tuned on last 20% of train.in (file order), then retrained on all.
Deterministic (seed=1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid to search on tuning split
GRID = [
    {"E": 4, "H": 16, "lr": 1e-3, "epochs": 50},
    {"E": 8, "H": 32, "lr": 3e-3, "epochs": 50},
    {"E": 16, "H": 64, "lr": 1e-3, "epochs": 50},
]
SEED = 1
BATCH = 64
L2 = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def train_eval(X_train, y_train, X_valid, y_valid, d, C, hp, rng):
    E, H, lr, epochs = hp["E"], hp["H"], hp["lr"], hp["epochs"]
    n_train = X_train.shape[0]

    # Initialize embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # MLP weights
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X, emb, W1, b1, W2, b2):
        # X: (n, d) uint8
        n = X.shape[0]
        # Embedding lookup: (n, d, E)
        embs = emb[np.arange(d), X.T].transpose(1, 0, 2)  # (n, d, E)
        flat = embs.reshape(n, d * E)  # (n, d*E)
        h = flat @ W1 + b1
        h = np.maximum(h, 0)
        out = h @ W2 + b2
        return out, flat, h

    def loss_grad(out, y):
        # out: (n, C), y: (n,)
        n = out.shape[0]
        probs = np.exp(out - out.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        return probs / n  # gradient w.r.t. out

    for _ in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_train[idx], y_train[idx]
            out, flat, h = forward(xb, emb, W1, b1, W2, b2)
            g_out = loss_grad(out, yb)  # (batch, C)

            # Gradients
            g_W2 = h.T @ g_out + L2 * W2
            g_b2 = g_out.sum(axis=0)
            g_h = g_out @ W2.T * (h > 0)
            g_W1 = flat.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            # Embedding gradients: g_flat = g_h @ W1.T  (batch, d*E)
            g_flat = g_h @ W1.T  # (batch, d*E)
            g_emb = np.zeros_like(emb)
            # Reshape g_flat to (batch, d, E)
            g_emb_flat = g_flat.reshape(-1, d, E)
            # Scatter-add: for each feature j, add g_emb_flat[:, j, :] to g_emb[j, X[:, j], :]
            for j in range(d):
                np.add.at(g_emb[j], xb[:, j], g_emb_flat[:, j, :])
            g_emb += L2 * emb

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Evaluate on validation
    out_val, _, _ = forward(X_valid, emb, W1, b1, W2, b2)
    y_pred = out_val.argmax(axis=1)
    acc = accuracy(y_valid, y_pred)
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_valid, y_valid = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_hp = None

    for hp in GRID:
        # Use a fresh RNG for each HP to keep deterministic across runs
        hp_rng = np.random.default_rng(SEED)
        acc, params = train_eval(X_train, y_train, X_valid, y_valid, d, C, hp, hp_rng)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_hp = hp

    print(f"Best HP: {best_hp}, val acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best HP
    rng = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, X[:1], y[:1], d, C, best_hp, rng)  # dummy valid
    emb, W1, b1, W2, b2 = final_params

    # Write weights.bin
    # Magic: 0x54414245 ("TABE" little-endian), d, E, H, C
    E, H = best_hp["E"], best_hp["H"]
    header = struct.pack("<5i", 0x54414245, d, E, H, C)
    # Embeddings: d * 256 * E floats
    emb_bytes = emb.astype("<f4").tobytes()
    # MLP weights
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte (class index).
 * Weights format: magic(0x54414245), d, E, H, C (int32),
 *   embeddings[d][256][E] (float32),
 *   W1[d*E][H], b1[H], W2[H][C], b2[C] (float32). */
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
    if (nw < 20 || hd[0] != 0x54414245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 14 || C != 2 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    long expected_bytes = 20 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *output = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            output[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(concat); free(hidden); free(output);
    if (x) free(x);
    free(hd);
    return 0;
}
```