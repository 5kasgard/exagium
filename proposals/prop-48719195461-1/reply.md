```hypothesis
Family: label-posembed. A shared byte embedding (256 x D) with position-specific linear heads (16 x D x 65) captures sequential patterns more efficiently than one-hot linear models and generalizes better than fixed n-grams by sharing statistical strength across positions via the embedding. If dev accuracy does not exceed 0.5157 (Kneser-Ney), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters to tune on the last 20% of train.in (by file order)
EMBED_DIMS = [16, 32, 64]
LRS = [1e-3, 3e-3]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1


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
    d = X_all.shape[1]  # 16

    # Split: last 20% for tuning
    n_all = len(X_all)
    split = int(0.8 * n_all)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_va, y_va = X_all[split:], y_all[split:]

    best_acc = -1.0
    best_D = EMBED_DIMS[0]
    best_lr = LRS[0]

    for D in EMBED_DIMS:
        for lr in LRS:
            rng = np.random.default_rng(SEED)
            # Embedding: 256 x D
            E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
            # Position-specific weights: 16 x D x C, biases: 16 x C
            W = (rng.uniform(-1, 1, (d, D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
            b = np.zeros((d, C), np.float32)

            params = [E, W, b]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

            n_tr = len(X_tr)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
            t = 0

            for _ in range(epochs):
                order = rng.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx = order[s:s + BATCH]
                    xb, yb = X_tr[idx], yb = y_tr[idx]
                    # Forward
                    emb = E[xb]  # (B, d, D)
                    logits = np.einsum('bdi,dic->bc', emb, W) + b.sum(axis=0)  # (B, C)
                    # Softmax + cross-entropy gradient
                    logits -= logits.max(axis=1, keepdims=True)
                    exp_logits = np.exp(logits)
                    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                    probs[np.arange(len(yb)), yb] -= 1.0
                    grad_logits = (probs / len(yb)).astype(np.float32)  # (B, C)
                    # Gradients
                    grad_W = np.einsum('bdi,bc->dic', emb, grad_logits) + L2 * W
                    grad_b = grad_logits.sum(axis=0) + L2 * b
                    # Embedding gradient: sum over positions
                    grad_emb = np.zeros_like(E)
                    for pos in range(d):
                        grad_emb[xb[:, pos]] += grad_logits @ W[pos].T
                    grad_emb += L2 * E
                    grads = [grad_emb, grad_W, grad_b]

                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr
                        v *= 0.999; v += 0.001 * gr * gr
                        p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

            # Evaluate on validation
            emb_va = E[X_va]
            logits_va = np.einsum('bdi,dic->bc', emb_va, W) + b.sum(axis=0)
            pred = logits_va.argmax(axis=1)
            acc = (pred == y_va).mean()
            if acc > best_acc:
                best_acc = acc
                best_D, best_lr = D, lr

    # Retrain on all data with best hyperparameters
    rng = np.random.default_rng(SEED)
    E = (rng.uniform(-1, 1, (256, best_D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W = (rng.uniform(-1, 1, (d, best_D, C)) * math.sqrt(6.0 / best_D)).astype(np.float32)
    b = np.zeros((d, C), np.float32)
    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n_all = len(X_all)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_all[idx], y_all[idx]
            emb = E[xb]
            logits = np.einsum('bdi,dic->bc', emb, W) + b.sum(axis=0)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            grad_W = np.einsum('bdi,bc->dic', emb, grad_logits) + L2 * W
            grad_b = grad_logits.sum(axis=0) + L2 * b
            grad_emb = np.zeros_like(E)
            for pos in range(d):
                grad_emb[xb[:, pos]] += grad_logits @ W[pos].T
            grad_emb += L2 * E
            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= best_lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    # Magic: 0x50454D42 ('PEMB'), d, D, C
    header = struct.pack("<4i", 0x50454D42, d, best_D, C)
    # E: 256 x D, then W: d x D x C, then b: d x C
    out = header + E.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x50454D42) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * (256L * D + (long)d * D * C + (long)d * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + 256L * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize logits with sum of biases over positions
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += b[p * C + c];
            logits[c] = sum;
        }

        // Add contributions from each position
        for (int p = 0; p < d; p++) {
            const float *e = E + (long)xi[p] * D;
            const float *wp = W + (long)p * D * C;
            for (int c = 0; c < C; c++) {
                float acc = 0.0f;
                for (int k = 0; k < D; k++) acc += e[k] * wp[(long)k * C + c];
                logits[c] += acc;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```