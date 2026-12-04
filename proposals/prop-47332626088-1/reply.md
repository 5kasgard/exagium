```hypothesis
Family: label-embmlp (positional embeddings + two-layer MLP). The 16-byte context is short but structured; n-gram models (label-kn) excel at local statistics but cannot generalize across similar contexts. A neural network with learned per-position byte embeddings (first layer summed over positions) followed by two ReLU layers can capture nonlinear interactions and share statistical strength across positions and byte values. Hyperparameters (H1, H2, LR, L2, epochs) are chosen on the tuning split (last 20% of train). If dev accuracy does not exceed 0.5157, the family fails to beat the n-gram baseline.
```

```python
"""label-embmlp: positional byte embeddings summed, then two ReLU layers.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x454D4231, d, H1, H2, C; float32 T1[d][256][H1], b1[H1],
W2[H1][H2], b2[H2], W3[H2][C], b3[C] (if H2>0 else W2[H1][C], b2[C])."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> grad (B, C)"""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def evaluate(Z, y, T1, b1, W2, b2, W3, b3, H2):
    n = Z.shape[0]
    # Z is (n, d*256) but we never materialize it; we use the same summing trick as infer.
    # For evaluation we can just loop over batches.
    BATCH = 1024
    correct = 0
    for s in range(0, n, BATCH):
        idx = slice(s, min(s+BATCH, n))
        z = Z[idx]
        # first layer
        h1 = z @ T1.reshape(-1, T1.shape[-1]) + b1  # (B, H1)
        h1 = np.maximum(h1, 0)
        if H2:
            h2 = h1 @ W2 + b2
            h2 = np.maximum(h2, 0)
            logits = h2 @ W3 + b3
        else:
            logits = h1 @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == y[idx]).sum()
    return correct / n

def train_on_split(X, y, X_val, y_val, d, C, H1, H2, LR, L2, BATCH, EPOCHS):
    k = d * 256
    # Initialize parameters
    T1 = (RNG.uniform(-1, 1, (d, 256, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    if H2:
        W2 = (RNG.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
        b2 = np.zeros(H2, np.float32)
        W3 = (RNG.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
        b3 = np.zeros(C, np.float32)
    else:
        W2 = (RNG.uniform(-1, 1, (H1, C)) * math.sqrt(6.0 / H1)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        W3 = b3 = None

    params = [T1, b1, W2, b2]
    if H2:
        params += [W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    T1_flat = T1.reshape(d*256, H1)

    for _ in range(EPOCHS):
        order = RNG.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]

            # Forward
            z = xb @ T1_flat + b1          # (B, H1)
            h1 = np.maximum(z, 0)
            if H2:
                h2 = h1 @ W2 + b2
                h2 = np.maximum(h2, 0)
                logits = h2 @ W3 + b3
            else:
                logits = h1 @ W2 + b2

            # Loss gradient
            g = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # Backward
            if H2:
                grad_W3 = h2.T @ g + L2 * W3
                grad_b3 = g.sum(0)
                gh2 = g @ W3.T * (h2 > 0)
                grad_W2 = h1.T @ gh2 + L2 * W2
                grad_b2 = gh2.sum(0)
                gh1 = gh2 @ W2.T * (h1 > 0)
            else:
                grad_W2 = h1.T @ g + L2 * W2
                grad_b2 = g.sum(0)
                gh1 = g @ W2.T * (h1 > 0)

            grad_T1_flat = xb.T @ gh1 + L2 * T1_flat
            grad_b1 = gh1.sum(0)

            grads = [grad_T1_flat.reshape(d, 256, H1), grad_b1, grad_W2, grad_b2]
            if H2:
                grads += [grad_W3, grad_b3]

            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * m / (np.sqrt(v) + 1e-8)

    return T1, b1, W2, b2, W3, b3

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # One-hot encode per position (for training only; we'll use the summed embedding trick)
    # Build Z as (n, d*256) one-hot
    n = X_bytes.shape[0]
    Z = np.zeros((n, d * 256), dtype=np.float32)
    for j in range(d):
        Z[np.arange(n), j*256 + X_bytes[:, j]] = 1.0

    # Tuning split: last 20%
    split = int(0.8 * n)
    Z_train, Z_val = Z[:split], Z[split:]
    y_train, y_val = y[:split], y[split:]

    # Grid search on tuning split
    best_acc = -1
    best_cfg = None
    for H1 in (64, 128):
        for H2 in (0, 64):
            for LR in (1e-3, 3e-3):
                for L2 in (1e-4, 3e-4):
                    EPOCHS = min(50, math.ceil(200000 / len(y_train)))
                    BATCH = 64
                    T1, b1, W2, b2, W3, b3 = train_on_split(
                        Z_train, y_train, Z_val, y_val, d, C, H1, H2, LR, L2, BATCH, EPOCHS)
                    acc = evaluate(Z_val, y_val, T1, b1, W2, b2, W3, b3, H2)
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = (H1, H2, LR, L2, EPOCHS, BATCH, T1, b1, W2, b2, W3, b3)
                    print(f"  H1={H1} H2={H2} LR={LR} L2={L2} -> val_acc={acc:.4f}", file=sys.stderr)

    H1, H2, LR, L2, EPOCHS, BATCH, *_ = best_cfg
    print(f"Best: H1={H1} H2={H2} LR={LR} L2={L2} val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    T1, b1, W2, b2, W3, b3 = train_on_split(
        Z, y, Z, y, d, C, H1, H2, LR, L2, BATCH, EPOCHS)

    # Pack weights
    # header: magic, d, H1, H2, C
    header = struct.pack("<5i", 0x454D4231, d, H1, H2, C)
    out = header
    out += T1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    if H2:
        out += W3.astype("<f4").tobytes()
        out += b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights layout: magic(0x454D4231), d, H1, H2, C; float32 T1[d][256][H1], b1[H1],
 *   W2[H1][H2], b2[H2], (W3[H2][C], b3[C] if H2>0 else W2[H1][C], b2[C]). */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    size_t expected = 20
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * (H2 ? H2 : C)
        + 4L * (H2 ? H2 : C);
    if (H2) expected += 4L * H2 * C + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * (H2 ? H2 : C);
    const float *W3 = H2 ? b2 + H2 : NULL;
    const float *b3 = H2 ? W3 + (long)H2 * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = H2 ? malloc(sizeof(float) * H2) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: sum embeddings
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        if (H2) {
            // Second layer
            for (int v = 0; v < H2; v++) h2[v] = b2[v];
            for (int u = 0; u < H1; u++) {
                float hu = h1[u];
                if (hu == 0.0f) continue;
                const float *w = W2 + (long)u * H2;
                for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
            }
            for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

            // Output layer
            for (int c = 0; c < C; c++) logits[c] = b3[c];
            for (int v = 0; v < H2; v++) {
                float hv = h2[v];
                if (hv == 0.0f) continue;
                const float *w = W3 + (long)v * C;
                for (int c = 0; c < C; c++) logits[c] += hv * w[c];
            }
        } else {
            // Direct to output
            for (int c = 0; c < C; c++) logits[c] = b2[c];
            for (int u = 0; u < H1; u++) {
                float hu = h1[u];
                if (hu == 0.0f) continue;
                const float *w = W2 + (long)u * C;
                for (int c = 0; c < C; c++) logits[c] += hu * w[c];
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```