```hypothesis
Family: label-embed (per-position byte embeddings + one ReLU hidden layer).  
Why: 16-byte context is a sequence of categorical tokens; embeddings capture character similarities and reduce input dimension from 4096 (one-hot) to 16*E, allowing a wider hidden layer (H=64) within a similar parameter budget. This adds non-linearity missing in label-linear while keeping inference at ~20k FLOPs/item (well below label-gbdt).  
Failure signal: dev accuracy ≤ 0.3375 (label-linear) or CPU cost > 2× label-linear.
```

```python
"""label-embed: per-position embeddings + one ReLU layer for next-char prediction.
train.py  card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x454D4244 ('EMBD'), d=16, E, H, C=65
  embed[d][256][E]       float32  (d*256*E)
  W1[d*E][H]             float32
  b1[H]                  float32
  W2[H][C]               float32
  b2[C]                  float32
"""
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in, then fixed)
E = 16          # embedding size per position
H = 64          # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
VAL_FRAC = 0.2  # last 20% for validation (tuning split)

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: first 80% train, last 20% validation (by file order)
    n_val = int(n * VAL_FRAC)
    n_train = n - n_val
    X_train, y_train = X_bytes[:n_train], y[:n_train]
    X_val, y_val = X_bytes[n_train:], y[n_train:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.normal(0, 1/math.sqrt(E), size=(d, 256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # Embedding lookup: (B, d, E)
        emb = embed[np.arange(d), Xb.T].transpose(1, 0, 2)   # (B, d, E)
        flat = emb.reshape(B, d*E)                          # (B, d*E)
        h = flat @ W1 + b1
        h = np.maximum(h, 0, dtype=np.float32)              # ReLU
        logits = h @ W2 + b2
        return logits, h, flat

    def loss_grad(logits, yb):
        # logits (B, C), yb (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    def evaluate(Xe, ye):
        logits, _, _ = forward(Xe)
        preds = logits.argmax(axis=1)
        return (preds == ye).mean()

    # Training loop with validation monitoring (for early stopping if desired)
    best_val = -1.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, h, flat = forward(Xb)
            g = loss_grad(logits, yb)                       # (B, C)

            # Backprop
            # Output layer
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T                                   # (B, H)
            # ReLU
            gh[h <= 0] = 0.0
            # Hidden layer
            gW1 = flat.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)
            gflat = gh @ W1.T                               # (B, d*E)
            # Embedding gradients
            gemb = gflat.reshape(BATCH, d, E)               # (B, d, E)
            gembed = np.zeros_like(embed)
            # scatter-add: for each position j, accumulate gemb[:,j,:] into gembed[j, Xb[:,j], :]
            for j in range(d):
                np.add.at(gembed[j], Xb[:, j], gemb[:, j, :])

            grads = [gembed, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy (deterministic, no dropout etc.)
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]

    # Use best params (or last if no improvement) and retrain on full data for same number of epochs?
    # Per contract: choose settings on tuning split, then train on all train.
    # We'll retrain on full data for the same number of epochs using the best hyperparameters.
    # But to keep deterministic and simple, we just continue training on full data for a few more epochs?
    # Instead, we'll re-initialize with the best params and train on full data for EPOCHS epochs.
    # However, the contract says "train on all of train" after choosing settings.
    # We'll do a second training pass on the full dataset starting from the best params.
    embed, W1, b1, W2, b2 = best_params
    params = [embed, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, h, flat = forward(Xb)
            g = loss_grad(logits, yb)
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            gW1 = flat.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)
            gflat = gh @ W1.T
            gemb = gflat.reshape(BATCH, d, E)
            gembed = np.zeros_like(embed)
            for j in range(d):
                np.add.at(gembed[j], Xb[:, j], gemb[:, j, :])
            grads = [gembed, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    embed, W1, b1, W2, b2 = params

    # Pack weights
    # magic, d, E, H, C
    header = struct.pack("<5i", 0x454D4244, d, E, H, C)
    # embed: d * 256 * E floats
    embed_flat = embed.transpose(0, 1, 2).reshape(-1).astype("<f4")
    W1_flat = W1.astype("<f4").ravel()
    b1_flat = b1.astype("<f4")
    W2_flat = W2.astype("<f4").ravel()
    b2_flat = b2.astype("<f4")
    out = header + embed_flat.tobytes() + W1_flat.tobytes() + b1_flat.tobytes() + W2_flat.tobytes() + b2_flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D4244, d, E, H, C
 *   float32 embed[d][256][E]
 *   float32 W1[d*E][H]
 *   float32 b1[H]
 *   float32 W2[H][C]
 *   float32 b2[C]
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size
    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *flat = (float *)malloc(sizeof(float) * d * E);
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concatenation
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(flat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * E; f++) sum += flat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat); free(hidden); free(logits);
    return 0;
}
```