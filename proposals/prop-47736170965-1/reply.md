```hypothesis
We propose a two-hidden-layer MLP with per-position byte embeddings (label-mlp2). This family extends the table family by adding a second hidden layer, allowing more complex interactions between context positions. Hyperparameters (hidden sizes, learning rate, regularization) are selected on the tuning split (last 20% of train). On this character prediction task, a deeper network should better capture sequential patterns than a single-layer MLP or linear model, potentially surpassing Kneser-Ney's 0.5157 accuracy. If validation accuracy on the tuning split does not exceed 0.50 with any configuration, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed seed for final training
SEED = 1
# Grid search configurations: (H1, H2, LR, L2, epochs_for_search)
CONFIGS = [
    (128, 64, 3e-3, 1e-4, 10),
    (256, 128, 3e-3, 1e-4, 10),
    (128, 64, 1e-3, 1e-5, 10),
    (256, 128, 1e-3, 1e-5, 10),
]
BATCH = 64
FULL_EPOCHS = 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, H1, H2, LR, L2, epochs, rng, C, d):
    """Train on given data, return parameters and final validation accuracy."""
    n = X.shape[0]
    # Parameters
    T = (rng.uniform(-1, 1, (d, 256, H1)) * math.sqrt(6.0 / (256))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [T, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]          # (batch,)
            bs = xb.shape[0]

            # Forward
            acc1 = np.tile(b1, (bs, 1))                     # (bs, H1)
            for j in range(d):
                acc1 += T[j, xb[:, j], :]                    # (bs, H1)
            h1 = np.maximum(acc1, 0)                         # ReLU
            acc2 = h1 @ W2 + b2                              # (bs, H2)
            h2 = np.maximum(acc2, 0)                         # ReLU
            logits = h2 @ W3 + b3                            # (bs, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            dlogits = probs / bs                              # (bs, C)

            # Backward
            dW3 = h2.T @ dlogits + L2 * W3
            db3 = dlogits.sum(axis=0)
            dh2 = dlogits @ W3.T
            dh2 *= (h2 > 0)
            dW2 = h1.T @ dh2 + L2 * W2
            db2 = dh2.sum(axis=0)
            dh1 = dh2 @ W2.T
            dh1 *= (h1 > 0)
            db1 = dh1.sum(axis=0)
            dT = np.zeros_like(T)
            for j in range(d):
                np.add.at(dT[j], xb[:, j], dh1)

            grads = [dT, db1, dW2, db2, dW3, db3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def evaluate(X, y, params, C, d):
    n = X.shape[0]
    T, b1, W2, b2, W3, b3 = params
    correct = 0
    for s in range(0, n, BATCH):
        xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        bs = xb.shape[0]
        acc1 = np.tile(b1, (bs, 1))
        for j in range(d):
            acc1 += T[j, xb[:, j], :]
        h1 = np.maximum(acc1, 0)
        acc2 = h1 @ W2 + b2
        h2 = np.maximum(acc2, 0)
        logits = h2 @ W3 + b3
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1.0
    best_params = None
    best_config = None

    # Grid search
    for idx, (H1, H2, LR, L2, epochs) in enumerate(CONFIGS):
        rng = np.random.default_rng(123 + idx)
        params = train_model(X_train, y_train, H1, H2, LR, L2, epochs, rng, C, d)
        acc = evaluate(X_val, y_val, params, C, d)
        print(f"Config {idx}: H1={H1} H2={H2} LR={LR} L2={L2} val_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_config = (H1, H2, LR, L2)

    print(f"Best config: H1={best_config[0]} H2={best_config[1]} LR={best_config[2]} L2={best_config[3]} val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    H1, H2, LR, L2 = best_config
    rng = np.random.default_rng(SEED)
    final_params = train_model(X, y, H1, H2, LR, L2, FULL_EPOCHS, rng, C, d)

    # Save weights
    T, b1, W2, b2, W3, b3 = final_params
    magic = 0x54424C32  # 'TBL2'
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # T: (d, 256, H1) -> flatten in C order
    body = T.astype("<f4").tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    body += W3.astype("<f4").tobytes()
    body += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP with per-position embeddings: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 20 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected_floats = (long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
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

        // Layer 1: per-position embeddings
        memcpy(acc1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) h1[u] = acc1[u] > 0.0f ? acc1[u] : 0.0f;

        // Layer 2
        for (int v = 0; v < H2; v++) acc2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += hu * w[v];
        }
        for (int v = 0; v < H2; v++) h2[v] = acc2[v] > 0.0f ? acc2[v] : 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```