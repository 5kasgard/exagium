```hypothesis
Family: label-sharedffn (Shared-Embedding Feedforward Network). Instead of per-position one-hot tables, use a shared 256×D character embedding matrix plus 16×D learned positional embeddings; concatenate the 16 position-tagged embeddings (16D-d vector), pass through one ReLU hidden layer (size H), then linear to 65 classes. This factorization drastically reduces parameters vs. label-linear/MLP, forces generalization across positions, preserves order via positional embeddings, and mirrors the Bengio 2003 neural n-gram LM that outperforms Kneser-Ney on character tasks when data is sufficient. If dev accuracy ≤ 0.515 (label-kn) or inference cost ≥ 2× label-linear, the hypothesis fails.
```
```python
"""label-sharedffn: Shared-embedding feedforward LM for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared char_emb[256,D] + pos_emb[16,D] -> concat 16 positions -> ReLU(H) -> linear(65).
Tunes D,H,LR,L2 on last 20% of train (validation), then retrains on full train. Deterministic, single-thread."""
import json, math, struct, sys, os

import numpy as np

SEED = 1
VAL_FRACTION = 0.2
SAMPLES = 600000
BATCH = 64
MAX_EPOCHS = 100

# Hyperparameter grid (tuned on validation split)
GRID = {
    'D': [32, 48, 64],
    'H': [64, 128, 256],
    'LR': [1e-3, 3e-3, 1e-2],
    'L2': [1e-4, 3e-4, 1e-3],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_inputs(X, card):
    """One-hot per position for linear baseline compatibility; not used in sharedffn."""
    pass

def forward(X, char_emb, pos_emb, W1, b1, W2, b2, H):
    """X: (N, 16) uint8. Returns logits (N, 65)."""
    N, d = X.shape
    # Gather embeddings: (N, 16, D)
    D = char_emb.shape[1]
    seq_emb = char_emb[X] + pos_emb[None, :, :]  # (N, 16, D)
    # Concatenate: (N, 16*D)
    concat = seq_emb.reshape(N, -1).astype(np.float32)
    if H:
        hidden = np.maximum(concat @ W1 + b1, 0)  # (N, H)
        logits = hidden @ W2 + b2
    else:
        logits = concat @ W1 + b1
    return logits

def softmax_cross_entropy_grad(logits, y):
    """Return dlogits for cross-entropy, averaged over batch."""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def evaluate(X, y, char_emb, pos_emb, W1, b1, W2, b2, H):
    logits = forward(X, char_emb, pos_emb, W1, b1, W2, b2, H)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_split(X, y, val_frac, card, hp, rng):
    """Train on (1-val_frac), validate on val_frac. Return best params and val acc."""
    N = X.shape[0]
    val_size = int(N * val_frac)
    idx = np.arange(N)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:-val_size], idx[-val_size:]
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    n_tr = X_tr.shape[0]

    D, H, LR, L2 = hp['D'], hp['H'], hp['LR'], hp['L2']
    d = card["input"]["bytes"]
    C = card["classes"]

    # Init parameters
    char_emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos_emb = (rng.uniform(-1, 1, (d, D)) * math.sqrt(6.0 / d)).astype(np.float32)
    in_dim = d * D
    if H:
        W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [char_emb, pos_emb, W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (in_dim, C)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [char_emb, pos_emb, W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    best_val = -1.0
    best_params = None
    patience = 5
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx_b = order[s:s+BATCH]
            x_b, y_b = X_tr[idx_b], y_tr[idx_b]
            # Forward
            N_b = x_b.shape[0]
            seq_emb = char_emb[x_b] + pos_emb[None, :, :]  # (B, 16, D)
            concat = seq_emb.reshape(N_b, -1)
            if H:
                hidden = np.maximum(concat @ W1 + b1, 0)
                logits = hidden @ W2 + b2
            else:
                logits = concat @ W1 + b1
            # Grad
            dlogits = softmax_cross_entropy_grad(logits, y_b)
            if H:
                dW2 = hidden.T @ dlogits + L2 * W2
                db2 = dlogits.sum(0)
                dhidden = dlogits @ W2.T
                dhidden[hidden <= 0] = 0
                dW1 = concat.T @ dhidden + L2 * W1
                db1 = dhidden.sum(0)
                dconcat = dhidden @ W1.T
            else:
                dW1 = concat.T @ dlogits + L2 * W1
                db1 = dlogits.sum(0)
                dconcat = dlogits @ W1.T
            # Backprop to embeddings
            dseq = dconcat.reshape(N_b, d, D)
            dchar = np.zeros_like(char_emb)
            dpos = np.zeros_like(pos_emb)
            np.add.at(dchar, x_b, dseq)
            dpos += dseq.sum(axis=0)
            dchar += L2 * char_emb
            dpos += L2 * pos_emb

            grads = [dchar, dpos, dW1, db1]
            if H:
                grads += [dW2, db2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_acc = evaluate(X_val, y_val, char_emb, pos_emb, W1, b1, W2 if H else None, b2 if H else None, H)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Grid search on validation split
    print("Tuning hyperparameters...", file=sys.stderr)
    best_overall = -1.0
    best_hp = None
    best_params = None
    for D in GRID['D']:
        for H in GRID['H']:
            for LR in GRID['LR']:
                for L2 in GRID['L2']:
                    hp = {'D': D, 'H': H, 'LR': LR, 'L2': L2}
                    params, val_acc = train_split(X, y, VAL_FRACTION, card, hp, rng)
                    print(f"  D={D} H={H} LR={LR} L2={L2} -> val_acc={val_acc:.4f}", file=sys.stderr)
                    if val_acc > best_overall:
                        best_overall = val_acc
                        best_hp = hp
                        best_params = params

    print(f"Best: {best_hp} val_acc={best_overall:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparams
    D, H, LR, L2 = best_hp['D'], best_hp['H'], best_hp['LR'], best_hp['L2']
    in_dim = d * D

    # Re-init with best params as starting point (or fresh init? Use best_params as warm start)
    char_emb, pos_emb = best_params[0], best_params[1]
    if H:
        W1, b1, W2, b2 = best_params[2], best_params[3], best_params[4], best_params[5]
    else:
        W1, b1 = best_params[2], best_params[3]
        W2 = b2 = None

    N = X.shape[0]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [char_emb, pos_emb, W1, b1] + ([W2, b2] if H else [])]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))

    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx_b = order[s:s+BATCH]
            x_b, y_b = X[idx_b], y[idx_b]
            N_b = x_b.shape[0]
            seq_emb = char_emb[x_b] + pos_emb[None, :, :]
            concat = seq_emb.reshape(N_b, -1)
            if H:
                hidden = np.maximum(concat @ W1 + b1, 0)
                logits = hidden @ W2 + b2
            else:
                logits = concat @ W1 + b1
            dlogits = softmax_cross_entropy_grad(logits, y_b)
            if H:
                dW2 = hidden.T @ dlogits + L2 * W2
                db2 = dlogits.sum(0)
                dhidden = dlogits @ W2.T
                dhidden[hidden <= 0] = 0
                dW1 = concat.T @ dhidden + L2 * W1
                db1 = dhidden.sum(0)
                dconcat = dhidden @ W1.T
            else:
                dW1 = concat.T @ dlogits + L2 * W1
                db1 = dlogits.sum(0)
                dconcat = dlogits @ W1.T
            dseq = dconcat.reshape(N_b, d, D)
            dchar = np.zeros_like(char_emb)
            dpos = np.zeros_like(pos_emb)
            np.add.at(dchar, x_b, dseq)
            dpos += dseq.sum(axis=0)
            dchar += L2 * char_emb
            dpos += L2 * pos_emb

            grads = [dchar, dpos, dW1, db1]
            if H:
                grads += [dW2, db2]

            t += 1
            params_list = [char_emb, pos_emb, W1, b1] + ([W2, b2] if H else [])
            for i, (p, gr) in enumerate(zip(params_list, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, H, C, then arrays in order
    # char_emb[256,D], pos_emb[16,D], W1[in_dim,W], b1[W], (W2[H,C], b2[C])
    W = H if H else C
    magic = 0x5348464E  # 'SHFN'
    out = struct.pack("<5i", magic, d, D, H, C)
    out += char_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-sharedffn inference: ./infer weights.bin in.rec N
 * Shared-embedding feedforward LM. Weights format:
 *   int32 magic=0x5348464E, d=16, D, H, C
 *   float32 char_emb[256][D], pos_emb[16][D]
 *   float32 W1[d*D][W], b1[W]  where W = H if H>0 else C
 *   if H>0: float32 W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x5348464E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    int W = H ? H : C;
    int in_dim = d * D;
    long expected = 20L
        + 4L * 256 * D
        + 4L * d * D
        + 4L * in_dim * W
        + 4L * W
        + (H ? (4L * H * C + 4L * C) : 0);
    if (C < 1 || C > 256 || nw != expected) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3;
    }
    const float *p = (const float *)(hd + 5);
    const float *char_emb = p; p += 256 * D;
    const float *pos_emb = p; p += d * D;
    const float *W1 = p; p += in_dim * W;
    const float *b1 = p; p += W;
    const float *W2 = H ? p : NULL; if (H) p += H * C;
    const float *b2 = H ? p : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * in_dim);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* Build concatenated embedding: for each position j, add char_emb[xi[j]] + pos_emb[j] */
        for (int j = 0; j < d; j++) {
            const float *ce = char_emb + (size_t)xi[j] * D;
            const float *pe = pos_emb + (size_t)j * D;
            float *out = concat + (size_t)j * D;
            for (int u = 0; u < D; u++) out[u] = ce[u] + pe[u];
        }
        /* First layer: concat * W1 + b1 */
        for (int w = 0; w < W; w++) {
            float sum = b1[w];
            for (int u = 0; u < in_dim; u++) sum += concat[u] * W1[(size_t)u * W + w];
            if (H) hidden[w] = sum > 0.0f ? sum : 0.0f;
            else logits[w] = sum;
        }
        if (H) {
            /* Second layer: hidden * W2 + b2 */
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```