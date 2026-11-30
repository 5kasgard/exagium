```hypothesis
Family: label-emb (embedding-based linear model). Each of the 16 context positions gets a learned embedding vector (dim E). Embeddings are concatenated and fed to a linear classifier. This captures positional character interactions more expressively than one-hot linear regression while keeping parameters modest (d*256*E + d*E*C). Inference is fast: 16 table lookups + one matrix-vector multiply. We expect dev accuracy > 0.3375 (label-linear) with similar or lower CPU cost. Failure: accuracy ≤ 0.3375 or instructions/item ≥ 1.5× label-linear.
```
```python
"""label-emb: embedding-based linear model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x454D424C, d, E, C; float32 embeddings[d][256][E], W[d*E][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
E_CANDIDATES = [4, 8, 16]  # embedding dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, E, rng, n_epochs):
    """Train on given data, return (embeddings, W, b)."""
    n, d = X.shape
    C = 65
    # Initialize embeddings: (d, 256, E)
    embeddings = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # Initialize W: (d*E, C)
    W = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [embeddings, W, b]
    # Adam state: list of (m, v) for each param array
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Gather embeddings and concatenate: (B, d*E)
            X_emb = np.empty((B, d * E), np.float32)
            for j in range(d):
                X_emb[:, j * E:(j + 1) * E] = embeddings[j, Xb[:, j]]

            # Forward
            logits = X_emb @ W + b                        # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient (softmax cross-entropy)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B                              # (B, C)

            # Gradients for W and b
            grad_W = X_emb.T @ grad_logits + L2 * W       # (d*E, C)
            grad_b = grad_logits.sum(axis=0)              # (C,)

            # Gradient for concatenated embeddings
            grad_X_emb = grad_logits @ W.T                # (B, d*E)

            # Scatter back to per-position embeddings
            grad_embeddings = np.zeros_like(embeddings)
            for j in range(d):
                gj = grad_X_emb[:, j * E:(j + 1) * E]     # (B, E)
                np.add.at(grad_embeddings[j], Xb[:, j], gj)
            grad_embeddings += L2 * embeddings

            grads = [grad_embeddings, grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return embeddings, W, b


def evaluate(X, y, embeddings, W, b):
    n, d = X.shape
    E = embeddings.shape[2]
    C = 65
    correct = 0
    for i in range(n):
        x_emb = np.empty(d * E, np.float32)
        for j in range(d):
            x_emb[j * E:(j + 1) * E] = embeddings[j, X[i, j]]
        logits = x_emb @ W + b
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)

    # Split: last 20% for tuning (file order)
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))

    # Grid search over E on tuning split
    best_E, best_acc = None, -1.0
    for E in E_CANDIDATES:
        # Use a fresh RNG for each candidate to keep deterministic
        cand_rng = np.random.default_rng(SEED + E)
        emb, W, b = train_model(X_train, y_train, E, cand_rng, n_epochs)
        acc = evaluate(X_tune, y_tune, emb, W, b)
        print(f"E={E}, tune_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc, best_E = acc, E

    print(f"Selected E={best_E} (tune_acc={best_acc:.4f})", file=sys.stderr)

    # Retrain on full data with best_E
    rng_full = np.random.default_rng(SEED)
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    embeddings, W, b = train_model(X, y, best_E, rng_full, n_epochs_full)

    # Export weights
    # Magic: 0x454D424C ("L B M E" in little-endian ASCII)
    magic = 0x454D424C
    E = best_E
    out = struct.pack("<4i", magic, d, E, C)
    out += embeddings.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index).
 * Weights format: magic(0x454D424C), d, E, C (int32 each), then
 *   float32 embeddings[d][256][E], W[(d*E)][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C != 65 || E <= 0 || E > 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }

        // Linear layer: scores = x_emb @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < d * E; f++) {
            float xf = x_emb[f];
            if (xf == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += xf * w[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```