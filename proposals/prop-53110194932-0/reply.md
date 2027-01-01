```hypothesis
A two-layer MLP with architecture chosen on the tuning split (last 20% of train.in) will exceed label-gbdt's 0.9791 dev accuracy while keeping inference cost below 41743 Ir/item. The model uses the same per-byte z-score encoding as label-linear, then a ReLU hidden layer (H1), a second ReLU layer (H2), and a linear output. Candidate architectures (H1,H2) ∈ {(64,32), (64,16), (32,16), (128,64), (128,32)} are trained for 50 epochs on the first 80% of train.in; the best is retrained on all train.in for 100 epochs. If no architecture beats 0.9791 on the tuning split, the family offers no improvement.
```

```python
"""label-mlp2l-tuned: two-layer MLP with architecture search on tuning split.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encoding: per-byte z-score (ordinal) or one-hot (categorical) as in label-linear.
Architecture search on last 20% of train.in (file order), then retrain on all."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Candidate architectures (H1, H2)
CANDIDATES = [(64, 32), (64, 16), (32, 16), (128, 64), (128, 32)]
TUNE_EPOCHS = 50  # epochs for architecture search

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_features(X, types):
    """Return list of encoding matrices E_j (256 x D_j) and total dim k."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def build_Z(X, enc):
    """X (n, d) -> Z (n, k) by concatenating enc[j][X[:,j]]."""
    n, d = X.shape
    parts = [enc[j][X[:, j]] for j in range(d)]
    return np.concatenate(parts, axis=1).astype(np.float32)

def train_mlp(Z, y, C, H1, H2, epochs, rng):
    """Train two-layer MLP: Z (n,k) -> H1 ReLU -> H2 ReLU -> C linear.
    Returns params: W1(k,H1), b1(H1), W2(H1,H2), b2(H2), W3(H2,C), b3(C)."""
    n, k = Z.shape
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            # forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g3 = (probs / len(yy)).astype(np.float32)  # dL/dlogits
            # backprop
            grad_W3 = h2.T @ g3 + L2 * W3
            grad_b3 = g3.sum(0)
            gh2 = g3 @ W3.T
            gh2[a2 <= 0] = 0  # ReLU grad
            grad_W2 = h1.T @ gh2 + L2 * W2
            grad_b2 = gh2.sum(0)
            gh1 = gh2 @ W2.T
            gh1[a1 <= 0] = 0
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

def eval_mlp(Z, y, params):
    W1, b1, W2, b2, W3, b3 = params
    a1 = Z @ W1 + b1
    h1 = np.maximum(a1, 0)
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0)
    logits = h2 @ W3 + b3
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    n = X.shape[0]
    tune_size = n // 5  # last 20%
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Compute encodings on train split for architecture search
    enc_train = encode_features(X_train, types)
    Z_train = build_Z(X_train, enc_train)
    Z_tune = build_Z(X_tune, enc_train)

    best_acc = -1.0
    best_params = None
    best_arch = None
    best_enc = None

    for H1, H2 in CANDIDATES:
        rng = np.random.default_rng(SEED + H1 * 1000 + H2)
        params = train_mlp(Z_train, y_train, C, H1, H2, TUNE_EPOCHS, rng)
        acc = eval_mlp(Z_tune, y_tune, params)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_arch = (H1, H2)
            best_enc = enc_train

    # Retrain on full data with best architecture
    H1, H2 = best_arch
    enc_full = encode_features(X, types)
    Z_full = build_Z(X, enc_full)
    rng = np.random.default_rng(SEED + H1 * 1000 + H2)
    final_params = train_mlp(Z_full, y, C, H1, H2, MAX_EPOCHS, rng)

    # Prepare lookup tables for inference: T1[j, v, :] = enc_full[j][v] @ W1[offset:offset+D_j] + b1? 
    # Actually label-linear does: T = enc @ W1 (per feature), then adds b1 at inference.
    # We'll follow that pattern: precompute T1 (d, 256, H1) and b1, then W2,b2,W3,b3.
    W1, b1, W2, b2, W3, b3 = final_params
    T1_list = []
    off = 0
    for j, E in enumerate(enc_full):
        D = E.shape[1]
        # E (256, D) @ W1[off:off+D, :] (D, H1) -> (256, H1)
        T1_list.append((E.astype(np.float32) @ W1[off:off+D]).astype(np.float32))
        off += D
    T1 = np.stack(T1_list)  # (d, 256, H1)

    # Pack weights: magic, d, H1, H2, C, then T1, b1, W2, b2, W3, b3 (all float32 little-endian)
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
/* label-mlp2l-tuned inference: ./infer weights.bin in.rec N
 * Two-layer MLP with per-byte z-score lookup tables (like label-linear).
 * Weights format: int32 magic(0x4D4C5032), d, H1, H2, C;
 * float32 T1[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || H1 < 1 || H2 < 1 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L
        + 4L * d * 256 * H1       // T1
        + 4L * H1                 // b1
        + 4L * H1 * H2            // W2
        + 4L * H2                 // b2
        + 4L * H2 * C             // W3
        + 4L * C;                 // b3
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Layer 1: acc1 = b1 + sum_j T1[j][xi[j]]
        for (int u = 0; u < H1; u++) acc1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) h1[u] = acc1[u] > 0.0f ? acc1[u] : 0.0f;
        // Layer 2: acc2 = b2 + h1 @ W2
        for (int v = 0; v < H2; v++) acc2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += hu * w[v];
        }
        // ReLU
        for (int v = 0; v < H2; v++) h2[v] = acc2[v] > 0.0f ? acc2[v] : 0.0f;
        // Output layer: logits = b3 + h2 @ W3
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```