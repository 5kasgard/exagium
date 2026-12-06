```hypothesis
Family: label-deepmlp — a two-hidden-layer MLP with per-position byte embeddings and ReLU activations.
Why: The 16-byte context in tinyshakespeare benefits from modeling higher-order character interactions; a deeper network with sufficient capacity can capture longer-range dependencies better than a single-layer MLP or n-gram models, while remaining fast at inference.
Falsification: If dev accuracy ≤ 0.5157 (label-kn) or inference cost (Ir/item) exceeds label-kn significantly, the hypothesis fails.
```

```python
"""Two-hidden-layer MLP with per-position byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Architecture: input (16 bytes) -> embeddings (sum) -> H1 ReLU -> H2 ReLU -> 65 logits.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights: magic 0x44454550, d, H1, H2, C; float32 T1[d*256*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS_TUNE = 30
MAX_EPOCHS_FULL = 100
SAMPLES_PER_EPOCH = 600000  # for epoch count heuristic
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-5]
H1_GRID = [128, 256]
H2_GRID = [64, 128]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    n_all = X_all.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n_all)
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]
    n_train = X_train.shape[0]

    # Determine unique values per position from training portion (for embedding size)
    # We'll use full 256 tables for simplicity, but only update seen values.
    # Build list of unique values per position for possible shrinkage (not used here).

    best_acc = -1.0
    best_cfg = None
    best_params = None

    rng = np.random.default_rng(SEED)

    for H1 in H1_GRID:
        for H2 in H2_GRID:
            for lr in LR_GRID:
                for l2 in L2_GRID:
                    # Initialize parameters
                    # T1: (d, 256, H1)
                    T1 = np.zeros((d, 256, H1), dtype=np.float32)
                    b1 = np.zeros(H1, dtype=np.float32)
                    # W2: (H1, H2)
                    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
                    b2 = np.zeros(H2, dtype=np.float32)
                    # W3: (H2, C)
                    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
                    b3 = np.zeros(C, dtype=np.float32)

                    params = [T1, b1, W2, b2, W3, b3]
                    # Adam state
                    m = [np.zeros_like(p) for p in params]
                    v = [np.zeros_like(p) for p in params]
                    t = 0

                    epochs = min(MAX_EPOCHS_TUNE, math.ceil(SAMPLES_PER_EPOCH / n_train))
                    for ep in range(epochs):
                        order = rng.permutation(n_train)
                        for s in range(0, n_train, BATCH):
                            idx = order[s:s + BATCH]
                            xb = X_train[idx]  # (B, d)
                            yb = y_train[idx]  # (B,)
                            B = len(yb)

                            # Forward
                            h1 = b1.copy()
                            for j in range(d):
                                h1 += T1[j, xb[:, j]]  # (B, H1)
                            h1_relu = np.maximum(h1, 0)
                            h2 = h1_relu @ W2 + b2
                            h2_relu = np.maximum(h2, 0)
                            logits = h2_relu @ W3 + b3  # (B, C)

                            # Softmax cross-entropy gradient
                            logits -= logits.max(axis=1, keepdims=True)
                            exp_logits = np.exp(logits)
                            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                            probs[np.arange(B), yb] -= 1.0
                            dlogits = probs / B  # (B, C)

                            # Backward
                            dW3 = h2_relu.T @ dlogits + l2 * W3
                            db3 = dlogits.sum(axis=0)
                            dh2_relu = dlogits @ W3.T
                            dh2 = dh2_relu * (h2 > 0)
                            dW2 = h1_relu.T @ dh2 + l2 * W2
                            db2 = dh2.sum(axis=0)
                            dh1_relu = dh2 @ W2.T
                            dh1 = dh1_relu * (h1 > 0)
                            db1 = dh1.sum(axis=0)
                            dT1 = np.zeros_like(T1)
                            for j in range(d):
                                # Accumulate gradients for each position
                                np.add.at(dT1[j], xb[:, j], dh1)

                            grads = [dT1, db1, dW2, db2, dW3, db3]

                            t += 1
                            for i, (p, g) in enumerate(zip(params, grads)):
                                m[i] = 0.9 * m[i] + 0.1 * g
                                v[i] = 0.999 * v[i] + 0.001 * g * g
                                m_hat = m[i] / (1 - 0.9 ** t)
                                v_hat = v[i] / (1 - 0.999 ** t)
                                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

                    # Evaluate on validation
                    n_val = X_val.shape[0]
                    correct = 0
                    for s in range(0, n_val, BATCH):
                        xb = X_val[s:s+BATCH]
                        yb = y_val[s:s+BATCH]
                        B = len(yb)
                        h1 = b1.copy()
                        for j in range(d):
                            h1 += T1[j, xb[:, j]]
                        h1 = np.maximum(h1, 0)
                        h2 = h1 @ W2 + b2
                        h2 = np.maximum(h2, 0)
                        logits = h2 @ W3 + b3
                        pred = logits.argmax(axis=1)
                        correct += (pred == yb).sum()
                    acc = correct / n_val
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = (H1, H2, lr, l2)
                        best_params = [p.copy() for p in params]
                    print(f"cfg H1={H1} H2={H2} lr={lr} l2={l2} -> val acc={acc:.4f}")

    print(f"Best cfg: {best_cfg} with val acc {best_acc:.4f}")
    H1, H2, lr, l2 = best_cfg
    T1, b1, W2, b2, W3, b3 = best_params

    # Retrain on full dataset with best config
    n_full = X_all.shape[0]
    epochs = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES_PER_EPOCH / n_full))
    params = [T1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            xb = X_all[idx]
            yb = y_all[idx]
            B = len(yb)

            h1 = b1.copy()
            for j in range(d):
                h1 += T1[j, xb[:, j]]
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B

            dW3 = h2_relu.T @ dlogits + l2 * W3
            db3 = dlogits.sum(axis=0)
            dh2_relu = dlogits @ W3.T
            dh2 = dh2_relu * (h2 > 0)
            dW2 = h1_relu.T @ dh2 + l2 * W2
            db2 = dh2.sum(axis=0)
            dh1_relu = dh2 @ W2.T
            dh1 = dh1_relu * (h1 > 0)
            db1 = dh1.sum(axis=0)
            dT1 = np.zeros_like(T1)
            for j in range(d):
                np.add.at(dT1[j], xb[:, j], dh1)

            grads = [dT1, db1, dW2, db2, dW3, db3]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic 0x44454550 ("DEEP" in little-endian)
    magic = 0x44454550
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # Flatten in order: T1 (d*256*H1), b1 (H1), W2 (H1*H2), b2 (H2), W3 (H2*C), b3 (C)
    out_bytes = header
    out_bytes += T1.astype("<f4").tobytes()
    out_bytes += b1.astype("<f4").tobytes()
    out_bytes += W2.astype("<f4").tobytes()
    out_bytes += b2.astype("<f4").tobytes()
    out_bytes += W3.astype("<f4").tobytes()
    out_bytes += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Deep MLP (two hidden layers) for next-character prediction.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x44454550, d, H1, H2, C (int32 each), then float32 arrays:
 *   T1[d*256*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C] */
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
    if (nw < 20 || hd[0] != 0x44454550) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h1 = b1 + sum_j T1[j, xi[j]]
        memcpy(h1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // h2 = h1 @ W2 + b2
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum;
        }
        // ReLU
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h1); free(h2); free(logits);
    return 0;
}
```