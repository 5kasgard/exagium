```hypothesis
Family: label-embedding-mlp (per-position byte embeddings + one ReLU hidden layer).
Why: The 16-byte context has strong positional and semantic patterns (e.g., letters vs punctuation). One-hot linear models are high-dimensional and ignore interactions; dense embeddings capture byte similarities and a hidden layer models cross-position interactions with far fewer parameters (e.g., E=8, H=64 → ~45k weights vs 266k). This should exceed label-linear's 0.3375 accuracy while keeping inference fast (O(d*E*H) operations).
Failure: Dev accuracy ≤ 0.3375 or inference cost > 7360 Ir/item (label-linear's cost).
```

```python
"""label-embedding-mlp: per-position byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train.
Weights format: int32 magic 0x454D424D, d, E, H, C; float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C].
If H=0: linear on embeddings (W1 becomes [d*E][C], b1 becomes [C]).
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters for final training (will be tuned on validation split)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_TUNE = 30
MAX_EPOCHS_FULL = 50
PATIENCE = 5

# Candidate (E, H) pairs to try on tuning split
CANDIDATES = [(4, 0), (4, 32), (4, 64), (8, 0), (8, 32), (8, 64), (8, 128), (16, 0), (16, 64), (16, 128)]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of softmax cross-entropy w.r.t logits, shape (N, C)."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def train_model(X, y, X_val, y_val, d, C, E, H, epochs, lr, l2, batch, seed, verbose=False):
    """Train and return (params, val_acc). params dict with keys: emb, W1, b1, W2, b2."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    # Initialize embeddings: d x 256 x E
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # Initialize hidden layer
    if H:
        W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, C)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, W1, b1]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    patience = PATIENCE
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # Forward
            # Embedding lookup: (batch, d, E)
            emb_seq = emb[:, xb.T].transpose(1, 0, 2)  # (batch, d, E)
            z = emb_seq.reshape(batch, d * E)           # (batch, d*E)
            if H:
                h = np.maximum(z @ W1 + b1, 0)          # ReLU
                logits = h @ W2 + b2
            else:
                logits = z @ W1 + b1
            # Backward
            g = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            if H:
                gW2 = h.T @ g + l2 * W2
                gb2 = g.sum(0)
                gh = g @ W2.T
                gh[h <= 0] = 0
                gW1 = z.T @ gh + l2 * W1
                gb1 = gh.sum(0)
                # embedding gradients: need to scatter
                gz = gh @ W1.T  # (batch, d*E)
                gz = gz.reshape(batch, d, E)
                gemb = np.zeros_like(emb)
                # gemb[pos, byte, :] += sum over batch of gz[batch, pos, :] where xb[batch, pos] == byte
                # We'll accumulate via loop over positions (d=16 small)
                for pos in range(d):
                    bytes_pos = xb[:, pos]
                    for b in range(batch):
                        gemb[pos, bytes_pos[b]] += gz[b, pos]
                gemb += l2 * emb
                grads = [gemb, gW1, gb1, gW2, gb2]
            else:
                gW1 = z.T @ g + l2 * W1
                gb1 = g.sum(0)
                gz = g @ W1.T
                gz = gz.reshape(batch, d, E)
                gemb = np.zeros_like(emb)
                for pos in range(d):
                    bytes_pos = xb[:, pos]
                    for b in range(batch):
                        gemb[pos, bytes_pos[b]] += gz[b, pos]
                gemb += l2 * emb
                grads = [gemb, gW1, gb1]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        if X_val is not None:
            val_acc = evaluate(X_val, y_val, d, C, E, H, params, batch=1024)
            if verbose:
                print(f"  epoch {epoch+1}: val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
                patience = PATIENCE
            else:
                patience -= 1
                if patience == 0:
                    if verbose:
                        print(f"  early stopping at epoch {epoch+1}", file=sys.stderr)
                    break
    if best_params is not None:
        params = best_params
    return params, best_val_acc

def evaluate(X, y, d, C, E, H, params, batch=1024):
    emb, W1, b1 = params[0], params[1], params[2]
    if H:
        W2, b2 = params[3], params[4]
    n = X.shape[0]
    correct = 0
    for s in range(0, n, batch):
        xb, yb = X[s:s+batch], y[s:s+batch]
        b = xb.shape[0]
        emb_seq = emb[:, xb.T].transpose(1, 0, 2)
        z = emb_seq.reshape(b, d * E)
        if H:
            h = np.maximum(z @ W1 + b1, 0)
            logits = h @ W2 + b2
        else:
            logits = z @ W1 + b1
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_all.shape[0]
    # Split: last 20% for tuning
    split = n_total - n_total // 5
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    print(f"Total {n_total}, train {split}, val {n_total-split}", file=sys.stderr)
    best_acc = -1.0
    best_EH = None
    best_params = None

    for E, H in CANDIDATES:
        print(f"Trying E={E}, H={H}...", file=sys.stderr)
        params, val_acc = train_model(X_train, y_train, X_val, y_val, d, C, E, H,
                                      MAX_EPOCHS_TUNE, LR, L2, BATCH, SEED, verbose=True)
        print(f"  val_acc={val_acc:.4f}", file=sys.stderr)
        if val_acc > best_acc:
            best_acc = val_acc
            best_EH = (E, H)
            best_params = params

    E, H = best_EH
    print(f"Best: E={E}, H={H} with val_acc={best_acc:.4f}. Retraining on full data...", file=sys.stderr)
    # Retrain on full data with same hyperparameters, more epochs, no validation
    final_params, _ = train_model(X_all, y_all, None, None, d, C, E, H,
                                  MAX_EPOCHS_FULL, LR, L2, BATCH, SEED, verbose=False)

    # Pack weights
    emb, W1, b1 = final_params[0], final_params[1], final_params[2]
    if H:
        W2, b2 = final_params[3], final_params[4]
    else:
        W2, b2 = None, None

    # Magic, d, E, H, C
    out = struct.pack("<5i", 0x454D424D, d, E, H, C)
    # Embeddings: d * 256 * E floats
    out += emb.astype("<f4").tobytes()
    # W1: (d*E) x (H if H else C)
    out += W1.astype("<f4").tobytes()
    # b1: (H if H else C)
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)
    print(f"Weights written: {len(out)} bytes", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-embedding-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: int32 magic 0x454D424D, d, E, H, C; float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C].
 * If H=0: W1 is [d*E][C], b1 is [C], no W2/b2.
 */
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
    if (d != 16 || C < 1 || C > 256 || E <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20;
    expected += 4L * d * 256 * E;           // emb
    expected += 4L * d * E * (H ? H : C);   // W1
    expected += 4L * (H ? H : C);           // b1
    if (H) {
        expected += 4L * H * C;             // W2
        expected += 4L * C;                 // b2
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * (H ? H : C);
    const float *W2 = H ? b1 + (H ? H : C) : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * E);
    float *h = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(z + j * E, e, E * sizeof(float));
        }
        // Hidden layer or direct to output
        if (H) {
            // h = ReLU(z @ W1 + b1)
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int v = 0; v < d * E; v++) sum += z[v] * W1[(long)v * H + u];
                h[u] = sum > 0.0f ? sum : 0.0f;
            }
            // scores = h @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
                scores[c] = sum;
            }
        } else {
            // scores = z @ W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int v = 0; v < d * E; v++) sum += z[v] * W1[(long)v * C + c];
                scores[c] = sum;
            }
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```