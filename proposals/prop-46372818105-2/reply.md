```hypothesis
Family: label-embed-linear (factorized linear model with shared byte embeddings).
Reason: The linear baseline uses 4096 position-specific one-hot features (16×256), ignoring that the same byte value has similar meaning across positions. A shared embedding (256×D) followed by a position-wise linear layer reduces parameters, adds inductive bias, and should generalize better on this character-level language task. If validation accuracy on the tuning split does not exceed label-linear's 0.3375, the factorization is not helping.
```

```python
"""label-embed-linear: factorized linear model with shared byte embeddings.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x454D4244, d=16, D, C=65; float32 E[256][D], W[d*D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D = 32                       # embedding dimension (tuned on last 20% of train.in)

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
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]                       # 16
    rng = np.random.default_rng(SEED)

    # --- tuning split (last 20%) ---
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    best_acc, best_params = -1.0, None
    for D_try in (16, 32, 64):
        for L2_try in (1e-5, 1e-4, 1e-3):
            # init
            E = (rng.uniform(-1, 1, (256, D_try)) * math.sqrt(6.0 / 256)).astype(np.float32)
            W = (rng.uniform(-1, 1, (d * D_try, C)) * math.sqrt(6.0 / (d * D_try))).astype(np.float32)
            b = np.zeros(C, np.float32)
            params = [E, W, b]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0
            n_tr = X_tr.shape[0]
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
            for _ in range(epochs):
                order = rng.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx = order[s:s + BATCH]
                    xb, yb = X_tr[idx], y_tr[idx]
                    B = xb.shape[0]
                    # forward
                    h = np.zeros((B, d * D_try), np.float32)
                    for j in range(d):
                        h[:, j * D_try:(j + 1) * D_try] = E[xb[:, j]]
                    logits = h @ W + b
                    # backward
                    g = softmax_cross_entropy_grad(logits, yb)
                    db = g.sum(axis=0)
                    dW = h.T @ g + L2_try * W
                    dh = g @ W.T
                    dE = np.zeros_like(E)
                    for j in range(d):
                        dE[xb[:, j]] += dh[:, j * D_try:(j + 1) * D_try]
                    dE += L2_try * E
                    grads = [dE, dW, db]
                    # Adam update
                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr
                        v *= 0.999; v += 0.001 * gr * gr
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # validate
            h_va = np.zeros((X_va.shape[0], d * D_try), np.float32)
            for j in range(d):
                h_va[:, j * D_try:(j + 1) * D_try] = E[X_va[:, j]]
            pred = (h_va @ W + b).argmax(axis=1)
            acc = (pred == y_va).mean()
            if acc > best_acc:
                best_acc, best_params = acc, (D_try, L2_try, E.copy(), W.copy(), b.copy())
    D, L2, E, W, b = best_params

    # --- retrain on full data ---
    n = X.shape[0]
    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]
            h = np.zeros((B, d * D), np.float32)
            for j in range(d):
                h[:, j * D:(j + 1) * D] = E[xb[:, j]]
            logits = h @ W + b
            g = softmax_cross_entropy_grad(logits, yb)
            db = g.sum(axis=0)
            dW = h.T @ g + L2 * W
            dh = g @ W.T
            dE = np.zeros_like(E)
            for j in range(d):
                dE[xb[:, j]] += dh[:, j * D:(j + 1) * D]
            dE += L2 * E
            grads = [dE, dW, db]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- export weights ---
    # magic 0x454D4244 ('EMBD' little-endian), d, D, C
    header = struct.pack("<4i", 0x454D4244, d, D, C)
    body = E.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-linear inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D4244, int32 d, D, C; float32 E[256][D], W[d*D][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (256L * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + 256L * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * d * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* build concatenated embedding h */
        for (int j = 0; j < d; j++) {
            const float *ej = E + (long)xi[j] * D;
            float *hj = h + (long)j * D;
            memcpy(hj, ej, D * sizeof(float));
        }
        /* logits = h @ W + b */
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int w = 0; w < d * D; w++) sum += h[w] * W[(long)w * C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(logits);
    return 0;
}
```