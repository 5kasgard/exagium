```hypothesis
The label-embed family uses shared byte embeddings across all 16 context positions, drastically reducing parameters compared to one-hot models and allowing the model to generalize character similarities. A small hidden ReLU layer adds nonlinearity. On the tuning split (last 20% of train.in), we select embedding dimension E and hidden size H. This should beat Kneser-Ney (0.5157) because neural embeddings capture subword regularities that n-grams miss. If dev accuracy ≤ 0.5157, the hypothesis fails.
```

```python
"""label-embed: shared byte embeddings + optional one-hidden-layer MLP for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters (E, H) chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x454D4245, int32 d,E,H,C; float32 emb[256*E], W1[(d*E)*H], b1[H], (W2[H*C], b2[C] if H>0 else W1[(d*E)*C], b1[C]).
"""
import json, math, struct, sys

import numpy as np

# Fixed training hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
TUNE_EPOCHS = 10
FINAL_EPOCHS = 50
SAMPLES_PER_EPOCH = 600000  # not used directly, we use epochs

# Grid for tuning (E, H). H=0 means linear (no hidden layer).
GRID = [(16, 0), (16, 32), (16, 64),
        (32, 0), (32, 32), (32, 64),
        (64, 0), (64, 32), (64, 64)]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns gradient (B, C) and loss."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    B = logits.shape[0]
    grad = probs.copy()
    grad[np.arange(B), y] -= 1.0
    grad /= B
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    return grad, loss

def evaluate(X, y, emb, W1, b1, W2, b2, H, C, d, E):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        Xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        B = Xb.shape[0]
        # embed: (B, d, E)
        emb_seq = emb[Xb]  # (B, d, E)
        flat = emb_seq.reshape(B, d*E)
        if H:
            hidden = np.maximum(flat @ W1 + b1, 0)
            logits = hidden @ W2 + b2
        else:
            logits = flat @ W1 + b1
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def train_model(X, y, E, H, C, d, epochs, rng, verbose=False):
    # Initialize parameters
    # embeddings: (256, E)
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (d*E, H)) * math.sqrt(6.0 / (d*E))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (d*E, C)) * math.sqrt(6.0 / (d*E))).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, W1, b1]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = Xb.shape[0]
            # Forward
            emb_seq = emb[Xb]  # (B, d, E)
            flat = emb_seq.reshape(B, d*E)
            if H:
                hidden_pre = flat @ W1 + b1
                hidden = np.maximum(hidden_pre, 0)
                logits = hidden @ W2 + b2
            else:
                logits = flat @ W1 + b1
            # Loss and grad
            grad_out, loss = softmax_cross_entropy_grad(logits, yb)
            epoch_loss += loss * B
            batches += 1
            # Backward
            if H:
                grad_W2 = hidden.T @ grad_out
                grad_b2 = grad_out.sum(axis=0)
                grad_hidden = grad_out @ W2.T
                grad_hidden[hidden_pre <= 0] = 0.0
                grad_W1 = flat.T @ grad_hidden
                grad_b1 = grad_hidden.sum(axis=0)
                grad_flat = grad_hidden @ W1.T
                # gradient wrt embeddings
                grad_emb = np.zeros_like(emb)
                grad_emb_seq = grad_flat.reshape(B, d, E)
                # scatter add
                np.add.at(grad_emb, Xb, grad_emb_seq)
            else:
                grad_W1 = flat.T @ grad_out
                grad_b1 = grad_out.sum(axis=0)
                grad_flat = grad_out @ W1.T
                grad_emb = np.zeros_like(emb)
                grad_emb_seq = grad_flat.reshape(B, d, E)
                np.add.at(grad_emb, Xb, grad_emb_seq)
            # L2 regularization
            if H:
                grad_W1 += L2 * W1
                grad_W2 += L2 * W2
            else:
                grad_W1 += L2 * W1
            # Adam update
            t += 1
            grads = [grad_emb, grad_W1, grad_b1] + ([grad_W2, grad_b2] if H else [])
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        if verbose:
            print(f"  epoch {ep+1}: loss={epoch_loss/n:.4f}")
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split: last 20% for tuning
    val_size = n // 5
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    best_acc = -1
    best_params = None
    best_E = best_H = None
    base_rng = np.random.default_rng(SEED)

    for E, H in GRID:
        rng = np.random.default_rng(SEED + E*1000 + H)  # deterministic per config
        if H:
            print(f"Tuning E={E}, H={H}...")
        else:
            print(f"Tuning E={E}, linear...")
        params = train_model(X_train, y_train, E, H, C, d, TUNE_EPOCHS, rng, verbose=False)
        emb, W1, b1 = params[0], params[1], params[2]
        if H:
            W2, b2 = params[3], params[4]
        else:
            W2, b2 = None, None
        acc = evaluate(X_val, y_val, emb, W1, b1, W2, b2, H, C, d, E)
        print(f"  val acc: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_E, best_H = E, H
            best_params = params

    print(f"Best: E={best_E}, H={best_H}, val_acc={best_acc:.4f}")
    # Retrain on all data
    rng = np.random.default_rng(SEED)
    print("Retraining on full data...")
    final_params = train_model(X, y, best_E, best_H, C, d, FINAL_EPOCHS, rng, verbose=True)
    emb, W1, b1 = final_params[0], final_params[1], final_params[2]
    if best_H:
        W2, b2 = final_params[3], final_params[4]
    else:
        W2, b2 = None, None

    # Write weights.bin
    # Header: magic, d, E, H, C
    header = struct.pack("<5i", 0x454D4245, d, best_E, best_H, C)
    # Embeddings: (256, E) -> flatten row-major
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    out = header + emb_bytes + W1_bytes + b1_bytes
    if best_H:
        W2_bytes = W2.astype("<f4").tobytes()
        b2_bytes = b2.astype("<f4").tobytes()
        out += W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)
    print(f"Written weights.bin ({len(out)} bytes)")

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D4245, int32 d,E,H,C; float32 emb[256*E], W1[(d*E)*H], b1[H], (W2[H*C], b2[C] if H>0).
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
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256 || E < 1 || H < 0) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected size
    long expected = 20;
    expected += 4L * 256 * E;           // embeddings
    expected += 4L * (d * E) * (H ? H : C); // W1
    expected += 4L * (H ? H : C);       // b1
    if (H) {
        expected += 4L * H * C;         // W2
        expected += 4L * C;             // b2
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    // Pointers into weight buffer
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256 * E;
    const float *b1 = W1 + (long)d * E * (H ? H : C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build flat embedding vector: concatenate embeddings for each of the d bytes
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        if (H) {
            // hidden = ReLU(flat * W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < d * E; f++) sum += flat[f] * W1[f * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden * W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = flat * W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int f = 0; f < d * E; f++) sum += flat[f] * W1[f * C + c];
                logits[c] = sum;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```