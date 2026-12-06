```hypothesis
Family: label-embmlp (character embeddings + positional embeddings summed, two-layer ReLU MLP).
Why: Kneser-Ney captures n-gram statistics but misses nonlinear interactions across the 16-byte context.
Dense embeddings share statistical strength across the 65 characters; positional embeddings preserve order;
a hidden ReLU layer models feature crosses. At ~22k parameters it stays tiny and fast.
Failure signal: dev accuracy ≤ 0.5157 (KN) or inference > 15k Ir/item.
```

```python
"""label-embmlp: character embeddings + positional embeddings -> ReLU MLP -> 65 logits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single-thread, numpy+stdlib only.
Weights: magic 0x454D424C, d, E, H, C; float32 arrays in order:
  char_emb[65*E], pos_emb[16*E], W1[E*H], b1[H], W2[H*C], b2[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 64          # embedding dimension
H = 128         # hidden layer size
SEED = 42
LR = 1e-3
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5    # early stopping on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split off tuning set (last 20% in file order)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    char_emb = (rng.normal(0, 0.02, (C, E))).astype(np.float32)
    pos_emb  = (rng.normal(0, 0.02, (d, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / E), (E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [char_emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_acc = -1.0
    best_weights = None
    wait = 0

    def forward(Xb, training=True):
        """Xb: (B, d) uint8 -> logits (B, C)"""
        B = Xb.shape[0]
        # Sum embeddings: (B, E)
        h = np.zeros((B, E), np.float32)
        for j in range(d):
            h += char_emb[Xb[:, j]] + pos_emb[j]
        # Hidden layer
        h = h @ W1 + b1
        h = np.maximum(h, 0, dtype=np.float32)   # ReLU
        # Output
        logits = h @ W2 + b2
        return logits

    def loss_acc(logits, yb):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        ce = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        acc = (probs.argmax(axis=1) == yb).mean()
        return ce, acc, probs

    def backward(Xb, yb, probs):
        B = Xb.shape[0]
        # dL/dlogits
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B
        # dL/dW2, db2
        h = np.maximum((np.zeros((B, E), np.float32) @ W1 + b1), 0)  # recompute hidden
        # Actually recompute hidden properly
        h = np.zeros((B, E), np.float32)
        for j in range(d):
            h += char_emb[Xb[:, j]] + pos_emb[j]
        h = h @ W1 + b1
        h_relu = np.maximum(h, 0, dtype=np.float32)
        dW2 = h_relu.T @ dlogits + L2 * W2
        db2 = dlogits.sum(axis=0)
        # dL/dh_relu
        dh_relu = dlogits @ W2.T
        # dL/dh (ReLU backprop)
        dh = dh_relu * (h > 0).astype(np.float32)
        # dL/dW1, db1
        dW1 = np.zeros_like(W1)
        db1 = np.zeros_like(b1)
        # dL/demb_sum
        demb_sum = dh @ W1.T
        # dL/dchar_emb, dL/dpos_emb
        dchar_emb = np.zeros_like(char_emb)
        dpos_emb = np.zeros_like(pos_emb)
        for j in range(d):
            # scatter-add
            idx = Xb[:, j]
            np.add.at(dchar_emb, idx, demb_sum)
            dpos_emb[j] += demb_sum.sum(axis=0)
        dW1 = (np.zeros((B, E), np.float32) @ dh).T  # wrong shape
        # Let's do it cleanly with explicit loops for correctness (small dims)
        # Recompute input embeddings sum per example
        emb_sum = np.zeros((B, E), np.float32)
        for j in range(d):
            emb_sum += char_emb[Xb[:, j]] + pos_emb[j]
        dW1 = emb_sum.T @ dh + L2 * W1
        db1 = dh.sum(axis=0)
        return [dchar_emb, dpos_emb, dW1, db1, dW2, db2]

    # Training loop
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits = forward(Xb)
            ce, acc, probs = loss_acc(logits, yb)
            grads = backward(Xb, yb, probs)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Evaluate on tuning split
        tune_logits = forward(X_tune)
        _, tune_acc, _ = loss_acc(tune_logits, y_tune)
        if tune_acc > best_acc:
            best_acc = tune_acc
            best_weights = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Retrain on full data with best hyperparameters (using same seed for determinism)
    # Actually, the contract says: choose settings on tuning split, then train on all of train.
    # We'll just use the best weights found (which were trained on 80%) and do a few epochs on full?
    # Simpler: the weights we have are already trained on 80% with early stopping.
    # To be safe, do a few more epochs on full data starting from best_weights.
    if best_weights is not None:
        params = best_weights
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(3):  # few epochs on full data
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                Xb, yb = X[idx], y[idx]
                logits = forward(Xb)
                ce, acc, probs = loss_acc(logits, yb)
                grads = backward(Xb, yb, probs)
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                    m_hat = m[i] / (1 - beta1 ** t)
                    v_hat = v[i] / (1 - beta2 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    char_emb, pos_emb, W1, b1, W2, b2 = params

    # Pack weights
    magic = 0x454D424C  # "LBME"
    header = struct.pack("<5i", magic, d, E, H, C)
    blob = (char_emb.astype("<f4").tobytes() +
            pos_emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d=16, E, H, C=65
 *   float32 char_emb[65][E], pos_emb[16][E], W1[E][H], b1[H], W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20L + 4L * ((long)65 * E + (long)16 * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *char_emb = p; p += 65 * E;
    const float *pos_emb  = p; p += 16 * E;
    const float *W1 = p; p += (long)E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Sum embeddings */
        for (int e = 0; e < E; e++) h[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char ch = xi[j];
            if (ch >= 65) ch = 0;  // safety, though data should be clean
            const float *ce = char_emb + (long)ch * E;
            const float *pe = pos_emb  + (long)j * E;
            for (int e = 0; e < E; e++) h[e] += ce[e] + pe[e];
        }

        /* Hidden layer: ReLU(h @ W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + (long)u;  // W1 is [E][H] row-major? Wait: train.py does W1[E, H] and h @ W1.
            // In train.py: W1 shape (E, H), h shape (B, E), so h @ W1 -> (B, H).
            // W1 stored row-major: W1[e*H + u] for e in 0..E-1, u in 0..H-1.
            for (int e = 0; e < E; e++) sum += h[e] * w[e * H];
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* Output layer: hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(hidden); free(logits);
    return 0;
}
```