```hypothesis
Family: label-embed-mlp (shared embedding + 1-hidden-layer MLP).
Why: The task is character-level language modeling with 16-byte context. label-kn (interpolated Kneser-Ney) is a strong n-gram baseline but cannot capture longer-range dependencies beyond its fixed order. A shared embedding across positions reduces parameters vs per-position one-hot (label-linear/mlp) and allows the model to generalize character identities across context positions. A single ReLU layer on top of concatenated embeddings adds non-linearity while keeping inference fast (two matrix multiplies). With tuned embedding/hidden sizes (e.g., 32/128) and Adam training on 24k examples, this should surpass 0.5157 accuracy.
Failure signal: If dev accuracy stays ≤0.5157 or inference cost exceeds label-kn significantly, the shared embedding hypothesis is insufficient for this context length.
```

```python
"""label-embed-mlp: shared character embedding + 1-hidden-layer ReLU MLP for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy. Chooses embed_dim/hidden_dim on tuning split (last 20%)."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 30
# Grid searched on tuning split (last 20% of train)
GRID = [(16, 64), (16, 128), (32, 64), (32, 128), (32, 256), (64, 128), (64, 256)]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    """Map byte value (0-255) -> class index (0-64). Unseen bytes map to 0 (newline)."""
    mp = np.zeros(256, dtype=np.int64)
    for idx, ch in enumerate(class_chars):
        mp[ord(ch)] = idx
    return mp

def train_eval(X_tr, y_tr, X_val, y_val, embed_dim, hidden_dim, C, rng, epochs=10):
    """Train on X_tr, return validation accuracy."""
    n_tr, d = X_tr.shape
    # Initialize
    emb = (rng.uniform(-1, 1, (C, embed_dim)) * math.sqrt(6.0 / C)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * embed_dim, hidden_dim)) * math.sqrt(6.0 / (d * embed_dim))).astype(np.float32)
    b1 = np.zeros(hidden_dim, np.float32)
    W2 = (rng.uniform(-1, 1, (hidden_dim, C)) * math.sqrt(6.0 / hidden_dim)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_idx):
        # X_idx: (n, d) int64
        n = X_idx.shape[0]
        flat = emb[X_idx].reshape(n, d * embed_dim)  # (n, d*E)
        h = flat @ W1 + b1
        h = np.maximum(h, 0, dtype=np.float32)
        logits = h @ W2 + b2
        return logits, h, flat

    def loss_grad(logits, y):
        n = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        return probs / n  # gradient w.r.t logits

    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, h, flat = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)
            # Backprop
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0.0
            g_W1 = flat.T @ g_h + L2 * W1
            g_b1 = g_h.sum(0)
            g_flat = g_h @ W1.T  # (B, d*E)
            # Embedding gradients: scatter-add
            g_emb = np.zeros_like(emb)
            for j in range(d):
                idxs = xb[:, j]
                np.add.at(g_emb, idxs, g_flat[:, j * embed_dim:(j + 1) * embed_dim])
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Validation accuracy
    val_logits, _, _ = forward(X_val)
    val_pred = val_logits.argmax(axis=1)
    return float((val_pred == y_val).mean()), params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    class_chars = card["class_chars"]
    mp = build_mapping(class_chars)

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Map input bytes to class indices
    X_idx = mp[X_bytes]

    n = X_idx.shape[0]
    split = int(0.8 * n)
    rng = np.random.default_rng(SEED)

    # Grid search on tuning split
    best_acc, best_cfg, best_params = -1, None, None
    for embed_dim, hidden_dim in GRID:
        acc, params = train_eval(X_idx[:split], y[:split], X_idx[split:], y[split:], embed_dim, hidden_dim, C, rng, epochs=MAX_EPOCHS)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, (embed_dim, hidden_dim), params
    embed_dim, hidden_dim = best_cfg
    emb, W1, b1, W2, b2 = best_params

    # Retrain on all data with best config (few more epochs)
    rng2 = np.random.default_rng(SEED)
    _, final_params = train_eval(X_idx, y, X_idx[:1], y[:1], embed_dim, hidden_dim, C, rng2, epochs=5)
    emb, W1, b1, W2, b2 = final_params

    # Save weights.bin: magic, d, embed_dim, hidden_dim, C; then arrays in float32 little-endian
    magic = 0x454D424C  # "LMBE"
    out = struct.pack("<5i", magic, d, embed_dim, hidden_dim, C)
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
/* label-embed-mlp inference: shared embedding + 1-hidden-layer ReLU MLP.
 * ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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

/* Hardcoded mapping from byte value -> class index (0..64) matching train.py's class_chars */
static int build_map(int map[256]) {
    const char *chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 256; i++) map[i] = 0;
    for (int i = 0; i < 65; i++) map[(unsigned char)chars[i]] = i;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)C * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)C * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    int map[256]; build_map(map);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* Embedding lookup + concat into flat vector (on the fly into hidden buffer as accumulator) */
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            int idx = map[xi[j]];
            const float *e = emb + (long)idx * E;
            const float *w = W1 + (long)j * E * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int e_i = 0; e_i < E; e_i++) sum += e[e_i] * w[(long)e_i * H + h];
                hidden[h] += sum;
            }
        }
        /* ReLU */
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        /* Output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```