```hypothesis
Family: label-mlp2s (two-layer MLP with per-position embeddings). The optdigits task has 64 ordinal pixel features (0-16) with spatial structure. A two-layer MLP can capture non-linear interactions better than linear or single-hidden-layer models. Using per-position lookup tables keeps inference fast (sum of embeddings + two small dense layers). We expect dev accuracy >0.975 (beating label-mlp16's 0.9770) with Ir/item <10000. If dev accuracy <=0.965 or Ir/item >15000, the model does not justify its complexity over label-linear.
```

```python
"""label-mlp2s: two-hidden-layer MLP with per-position ordinal embeddings.
Train: grid search on last 20% of train.in (tuning split) for H1, H2, LR, L2.
Retrain on full train with best config. Export weights as:
  int32 magic=0x4D4C5032, d, H1, H2, C
  float32 T1[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]"""
import json, math, struct, sys
import numpy as np

SEED = 123
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 200

# Grid for tuning (kept small for speed)
H1_OPTS = [32, 64]
H2_OPTS = [16, 32]
LR_OPTS = [1e-3, 3e-3]
L2_OPTS = [1e-4, 1e-3]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encodings(X, types):
    """Return list of encoding matrices E_j (256, D_j) and total dim K."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def train_mlp(Z, y, H1, H2, C, LR, L2, epochs, rng):
    n, K = Z.shape
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (K, H1)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g3 = (probs / len(yy)).astype(np.float32)
            # Backprop
            grad_W3 = h2.T @ g3 + L2 * W3
            grad_b3 = g3.sum(0)
            gh2 = g3 @ W3.T * (a2 > 0)
            grad_W2 = h1.T @ gh2 + L2 * W2
            grad_b2 = gh2.sum(0)
            gh1 = gh2 @ W2.T * (a1 > 0)
            grad_W1 = z.T @ gh1 + L2 * W1
            grad_b1 = gh1.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def accuracy(Z, y, params):
    W1, b1, W2, b2, W3, b3 = params
    a1 = Z @ W1 + b1
    h1 = np.maximum(a1, 0)
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0)
    logits = h2 @ W3 + b3
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Split: last 20% for tuning
    n = len(X)
    split = int(n * 0.8)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    # Build encodings on full train (as per contract: choose settings on tuning split, then train on all)
    # But for tuning we need encodings based on training split only? The contract says "choose them on the card's tuning split only (last 20% of train.in in file order), then train on all of train".
    # So we should build encodings using the training split (first 80%) for tuning, then rebuild on full train for final.
    # However, the example label-linear uses the whole train.in for encodings? Actually it uses the whole X (train.in) for encodings.
    # The contract: "If you choose settings, choose them on the card's tuning split only (last 20% of train.in, file order), then train on all of train."
    # This implies we can use the tuning split to select hyperparameters, but the final training uses all data.
    # For consistency, we'll compute encodings on the training split during tuning, and on full data for final.
    # But the test-time encodings must be derived from the training data used for final model.
    # We'll do: during grid search, compute encodings on X_tr, evaluate on X_tune.
    # Then for final model, compute encodings on full X.

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_enc = None

    for H1 in H1_OPTS:
        for H2 in H2_OPTS:
            for LR in LR_OPTS:
                for L2 in L2_OPTS:
                    enc_tr = build_encodings(X_tr, types)
                    K = sum(E.shape[1] for E in enc_tr)
                    Z_tr = np.concatenate([E[X_tr[:, j]] for j, E in enumerate(enc_tr)], axis=1).astype(np.float32)
                    Z_tune = np.concatenate([E[X_tune[:, j]] for j, E in enumerate(enc_tr)], axis=1).astype(np.float32)
                    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
                    params = train_mlp(Z_tr, y_tr, H1, H2, C, LR, L2, epochs, rng)
                    acc = accuracy(Z_tune, y_tune, params)
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = (H1, H2, LR, L2, epochs)
                        best_enc = enc_tr

    print(f"Best config: H1={best_cfg[0]}, H2={best_cfg[1]}, LR={best_cfg[2]}, L2={best_cfg[3]}, epochs={best_cfg[4]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    H1, H2, LR, L2, epochs = best_cfg
    enc_full = build_encodings(X, types)
    Z_full = np.concatenate([E[X[:, j]] for j, E in enumerate(enc_full)], axis=1).astype(np.float32)
    rng = np.random.default_rng(SEED)  # reset seed for deterministic final training
    params = train_mlp(Z_full, y, H1, H2, C, LR, L2, epochs, rng)

    W1, b1, W2, b2, W3, b3 = params
    # Build per-position lookup tables T1[d][256][H1]
    T1_list = []
    off = 0
    for j, E in enumerate(enc_full):
        D_j = E.shape[1]
        T1_j = (E.astype(np.float32) @ W1[off:off + D_j]).astype(np.float32)  # (256, H1)
        T1_list.append(T1_j)
        off += D_j
    T1 = np.stack(T1_list)  # (d, 256, H1)

    # Pack weights
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    out = header
    out += T1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp2s inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0-9).
 * Weights format:
 *   int32 magic=0x4D4C5032, d, H1, H2, C
 *   float32 T1[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C] */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Layer 1: sum embeddings
        for (int h = 0; h < H1; h++) acc1[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int h = 0; h < H1; h++) acc1[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H1; h++) if (acc1[h] < 0) acc1[h] = 0;
        // Layer 2
        for (int h = 0; h < H2; h++) acc2[h] = b2[h];
        for (int h1 = 0; h1 < H1; h1++) {
            float v = acc1[h1];
            if (v == 0) continue;
            const float *w = W2 + (long)h1 * H2;
            for (int h2 = 0; h2 < H2; h2++) acc2[h2] += v * w[h2];
        }
        // ReLU
        for (int h = 0; h < H2; h++) if (acc2[h] < 0) acc2[h] = 0;
        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b3[c];
        for (int h2 = 0; h2 < H2; h2++) {
            float v = acc2[h2];
            if (v == 0) continue;
            const float *w = W3 + (long)h2 * C;
            for (int c = 0; c < C; c++) scores[c] += v * w[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```