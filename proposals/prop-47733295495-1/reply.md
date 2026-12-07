```hypothesis
Family: label-embed-mlp2 — a two-hidden-layer MLP with learned per-position byte embeddings.
Why: Character-level language modeling benefits from distributed representations (embeddings) that capture similarity between characters, and from non-linear interactions across the 16-byte context. An n-gram model (label-kn) captures discrete statistics; a small MLP on embeddings can generalize across similar contexts and model longer-range dependencies more compactly.
Failure condition: If dev accuracy does not exceed 0.5157 (label-kn) at comparable or lower CPU cost (instructions/item), the hypothesis is not supported.
```

```python
"""label-embed-mlp2: two-hidden-layer MLP with per-position byte embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Architecture: 16 positions × 256 vocab → embedding dim E → concat (16*E) → ReLU(H1) → ReLU(H2) → 65 logits.
Hyperparameters (E, H1, H2) chosen on last 20% of train.in (tuning split), then retrained on all train.
Adam lr=3e-3, L2=1e-4, batch=64, max_epochs=100, samples_cap=600000.
Weights format (little-endian):
  int32 magic=0x454D4C32, d=16, E, H1, H2, C=65
  float32 embed[d*256*E], W1[(d*E)*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES_CAP, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Candidate configs (E, H1, H2) — tuned on the tuning split
CONFIGS = [
    (8, 64, 32),
    (16, 128, 64),
    (24, 192, 96),
    (12, 96, 48),
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (already averaged over batch)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def forward(params, x_emb, training=True):
    """params: (W1,b1,W2,b2,W3,b3). x_emb: (N, d*E). Returns (logits, cache)."""
    W1, b1, W2, b2, W3, b3 = params
    h1_pre = x_emb @ W1 + b1
    h1 = np.maximum(h1_pre, 0, dtype=np.float32)
    h2_pre = h1 @ W2 + b2
    h2 = np.maximum(h2_pre, 0, dtype=np.float32)
    logits = h2 @ W3 + b3
    cache = (x_emb, h1_pre, h1, h2_pre, h2) if training else None
    return logits, cache

def backward(params, cache, grad_out):
    """Backprop through two ReLU layers. Returns gradients for (W1,b1,W2,b2,W3,b3)."""
    W1, b1, W2, b2, W3, b3 = params
    x_emb, h1_pre, h1, h2_pre, h2 = cache
    # grad_out: (N, C)
    grad_W3 = h2.T @ grad_out
    grad_b3 = grad_out.sum(axis=0)
    grad_h2 = grad_out @ W3.T
    grad_h2[h2_pre <= 0] = 0.0  # ReLU derivative
    grad_W2 = h1.T @ grad_h2
    grad_b2 = grad_h2.sum(axis=0)
    grad_h1 = grad_h2 @ W2.T
    grad_h1[h1_pre <= 0] = 0.0
    grad_W1 = x_emb.T @ grad_h1
    grad_b1 = grad_h1.sum(axis=0)
    # Add L2 regularization gradients (already scaled by 1/N in grad_out? No, we add L2*param here)
    grad_W1 += L2 * W1
    grad_W2 += L2 * W2
    grad_W3 += L2 * W3
    return [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

def adam_step(params, grads, state, t):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_eval(config, X_tr, y_tr, X_te, y_te, epochs):
    """Train on (X_tr, y_tr), evaluate on (X_te, y_te). Returns (best_val_acc, params)."""
    d, E, H1, H2 = 16, *config
    C = 65
    rng = np.random.default_rng(SEED)
    # Embeddings: (d, 256, E) -> flatten to (d*256, E)
    embed = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    # Flattened embedding matrix for fast lookup: (d*256, E)
    embed_flat = embed.reshape(d * 256, E)
    # MLP params
    W1 = (rng.uniform(-1, 1, (d * E, H1)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n_tr = X_tr.shape[0]
    steps_per_epoch = math.ceil(n_tr / BATCH)
    max_steps = min(epochs * steps_per_epoch, math.ceil(SAMPLES_CAP / n_tr) * steps_per_epoch)
    t = 0
    best_val = -1.0
    best_params = None

    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n_tr)
        batch_idx = order[(step % steps_per_epoch) * BATCH : (step % steps_per_epoch + 1) * BATCH]
        x_batch = X_tr[batch_idx]
        y_batch = y_tr[batch_idx]
        # Embedding lookup: (B, d) -> (B, d*E)
        x_emb = embed_flat[x_batch.ravel()].reshape(len(batch_idx), d * E)
        logits, cache = forward(params, x_emb)
        grad_out = softmax_cross_entropy_grad(logits, y_batch)
        grads = backward(params, cache, grad_out)
        t += 1
        adam_step(params, grads, state, t)

        # Evaluate on tuning split every epoch
        if (step + 1) % steps_per_epoch == 0:
            # Vectorized eval on tuning set
            x_emb_te = embed_flat[X_te.ravel()].reshape(X_te.shape[0], d * E)
            logits_te, _ = forward(params, x_emb_te, training=False)
            val_acc = accuracy(logits_te, y_te)
            if val_acc > best_val:
                best_val = val_acc
                best_params = [p.copy() for p in params]
                best_embed = embed_flat.copy()
    return best_val, (best_embed, *best_params)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    tr_idx = np.arange(n - tune_size)
    te_idx = np.arange(n - tune_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    print(f"Train {len(tr_idx)}, tune {len(te_idx)}", file=sys.stderr)
    best_overall = -1.0
    best_config = None
    best_weights = None

    for config in CONFIGS:
        print(f"Trying config {config}...", file=sys.stderr)
        val_acc, weights = train_eval(config, X_tr, y_tr, X_te, y_te, epochs=20)
        print(f"  val acc = {val_acc:.4f}", file=sys.stderr)
        if val_acc > best_overall:
            best_overall = val_acc
            best_config = config
            best_weights = weights

    print(f"Best config {best_config} with val acc {best_overall:.4f}", file=sys.stderr)
    # Retrain on full data
    E, H1, H2 = best_config
    print("Retraining on full data...", file=sys.stderr)
    # We reuse train_eval but on full data with no validation (just train for MAX_EPOCHS)
    # We'll do a simplified full training using the same code but without validation.
    # For simplicity, we just train on all data for MAX_EPOCHS using the same procedure.
    embed_flat, W1, b1, W2, b2, W3, b3 = best_weights
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    rng = np.random.default_rng(SEED)
    n_full = X.shape[0]
    steps_per_epoch = math.ceil(n_full / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES_CAP / n_full) * steps_per_epoch)
    t = 0
    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n_full)
        batch_idx = order[(step % steps_per_epoch) * BATCH : (step % steps_per_epoch + 1) * BATCH]
        x_batch = X[batch_idx]
        y_batch = y[batch_idx]
        x_emb = embed_flat[x_batch.ravel()].reshape(len(batch_idx), d * E)
        logits, cache = forward(params, x_emb)
        grad_out = softmax_cross_entropy_grad(logits, y_batch)
        grads = backward(params, cache, grad_out)
        t += 1
        adam_step(params, grads, state, t)

    # Pack weights
    magic = 0x454D4C32
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    # Flatten embeddings already in embed_flat (d*256, E)
    out = header
    out += embed_flat.astype("<f4").tobytes()
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Written {len(out)} bytes to {sys.argv[4]}", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp2 inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: one byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D4C32, d=16, E, H1, H2, C=65
 *   float32 embed[d*256*E], W1[(d*E)*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C] */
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
    if (nw < 24 || hd[0] != 0x454D4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24L
        + (long)d * 256 * E
        + (long)d * E * H1 + H1
        + (long)H1 * H2 + H2
        + (long)H2 * C + C;
    if (nw != 4 * expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 4*expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *W1 = embed + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        // We'll compute h1 = ReLU( x_emb * W1 + b1 )
        // x_emb is (d*E) vector. We'll accumulate directly into h1_buf.
        for (int u = 0; u < H1; u++) h1_buf[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            for (int u = 0; u < H1; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * W1[((long)j * E + v) * H1 + u];
                h1_buf[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1_buf[u] < 0.0f) h1_buf[u] = 0.0f;

        // h2 = ReLU( h1 * W2 + b2 )
        for (int u = 0; u < H2; u++) h2_buf[u] = b2[u];
        for (int u = 0; u < H1; u++) {
            float hu = h1_buf[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2_buf[v] += hu * w[v];
        }
        for (int u = 0; u < H2; u++) if (h2_buf[u] < 0.0f) h2_buf[u] = 0.0f;

        // logits = h2 * W3 + b3
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int u = 0; u < H2; u++) {
            float hu = h2_buf[u];
            if (hu == 0.0f) continue;
            const float *w = W3 + (long)u * C;
            for (int c = 0; c < C; c++) logits[c] += hu * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```