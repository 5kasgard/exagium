```hypothesis
Family: label-embed (positional embeddings + linear classifier).
Why: The linear model (label-linear) uses a full weight matrix of size 16*256*65. By factorizing each position's weight matrix into an embedding matrix (256*D) and a shared output matrix (D*65), we reduce parameters and enforce a low-rank structure that may capture similarities between characters, improving generalization. This is similar to a continuous bag-of-words with positional embeddings, suitable for character-level language modeling.
Failure: If validation accuracy on the tuning split does not exceed label-linear's 0.3375, or if inference cost per item is higher than label-linear's 7359.9 Ir/item.
```

```python
"""label-embed: positional embeddings + linear classifier for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameter D (embedding dim) chosen on last 20% of train.in, then trained on all.
Exported weights: magic 0x454D4244, int32 d, D, C; float32 E[d][256][D], W[D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
D_CANDIDATES = [8, 16, 32, 64]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, D, C):
    """params: list of E_p (d arrays of (256,D)), W (D,C), b (C)"""
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        Xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        B = Xb.shape[0]
        sum_emb = np.zeros((B, D), dtype=np.float32)
        for p in range(d):
            sum_emb += params[p][Xb[:, p]]
        scores = sum_emb @ params[-2] + params[-1]
        pred = np.argmax(scores, axis=1)
        correct += np.sum(pred == yb)
    return correct / n


def train_on_split(X_tr, y_tr, X_val, y_val, d, D, C, rng):
    """Train model with given D, return (params, val_acc)."""
    # Initialize parameters
    params = []
    for _ in range(d):
        # He initialization for embeddings
        scale = math.sqrt(2.0 / 256)
        E = (rng.uniform(-1, 1, (256, D)) * scale).astype(np.float32)
        params.append(E)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(2.0 / D)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params.append(W)
    params.append(b)

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_val_acc = -1.0
    best_params = None
    wait = 0

    n = X_tr.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = MAX_EPOCHS * steps_per_epoch

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_tr[idx]
            yb = y_tr[idx]
            B = Xb.shape[0]

            # Forward
            sum_emb = np.zeros((B, D), dtype=np.float32)
            for p in range(d):
                sum_emb += params[p][Xb[:, p]]
            scores = sum_emb @ params[-2] + params[-1]

            # Softmax cross-entropy gradient
            max_scores = np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # dL/dscores

            # Gradients
            grads = [np.zeros_like(p) for p in params]
            # dW
            grads[-2] = sum_emb.T @ probs + L2 * params[-2]
            # db
            grads[-1] = np.sum(probs, axis=0)
            # dSumEmb
            dsum = probs @ params[-2].T
            for p in range(d):
                # accumulate gradient for each embedding row
                np.add.at(grads[p], Xb[:, p], dsum)

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        val_acc = accuracy(params, X_val, y_val, d, D, C)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: last 20% for tuning
    n = X.shape[0]
    split = n - n // 5
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Hyperparameter search
    best_D = D_CANDIDATES[0]
    best_val_acc = -1.0
    best_params = None

    for D in D_CANDIDATES:
        params, val_acc = train_on_split(X_tr, y_tr, X_val, y_val, d, D, C, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_D = D
            best_params = params

    # Retrain on full data with best_D
    print(f"Selected D={best_D}, val_acc={best_val_acc:.4f}", file=sys.stderr)
    final_params, _ = train_on_split(X, y, X_val, y_val, d, best_D, C, rng)

    # Pack weights
    # magic, d, D, C
    out = struct.pack("<4i", 0x454D4244, d, best_D, C)
    # Embeddings: d * 256 * D floats
    for p in range(d):
        out += final_params[p].astype("<f4").tobytes()
    # W: D * C
    out += final_params[-2].astype("<f4").tobytes()
    # b: C
    out += final_params[-1].astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D4244, int32 d, D, C; float32 E[d][256][D], W[D][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad header dims\n"); return 3; }

    // Expected weight size: 16 + 4*(d*256*D + D*C + C) bytes
    long expected = 16 + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);                 // [d][256][D]
    const float *W = E + (long)d * 256 * D;                   // [D][C]
    const float *b = W + (long)D * C;                         // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize sum_emb with zeros
        memset(sum_emb, 0, sizeof(float) * D);
        for (int p = 0; p < d; p++) {
            const float *emb_row = E + ((long)p * 256 + xi[p]) * D;
            for (int j = 0; j < D; j++) sum_emb[j] += emb_row[j];
        }

        // scores = sum_emb @ W + b
        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int j = 0; j < D; j++) acc += sum_emb[j] * W[(long)j * C + c];
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_emb);
    free(scores);
    return 0;
}
```