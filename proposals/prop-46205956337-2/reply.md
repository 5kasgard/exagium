```hypothesis
We propose a factorized embedding model (label-embed) that learns a low-dimensional embedding for each byte at each of the 16 positions, sums them, and applies a linear classifier. This reduces parameters from 16*256*65 (full linear) to 16*256*D + D*65, capturing byte similarities and improving generalization. It should beat label-linear (0.3375) on dev accuracy while being faster due to a smaller matrix multiply (D*65 vs 16*256*65). If it fails to exceed label-linear, it would indicate the task requires full-rank interactions or that the linear model's capacity is already sufficient.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning split
EMBED_DIMS = [8, 16, 32, 64]
LRS = [0.01, 0.003, 0.001]
EPOCHS = 30
BATCH = 256
L2 = 1e-4
SEED = 1
VAL_FRACTION = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # gradient w.r.t logits

def evaluate(emb, W, b, X, y):
    # emb: (16, 256, D), W: (D, C), b: (C,)
    n = X.shape[0]
    correct = 0
    for i in range(0, n, 1024):
        batch_X = X[i:i+1024]
        batch_y = y[i:i+1024]
        B = batch_X.shape[0]
        summed = np.zeros((B, emb.shape[2]), dtype=np.float32)
        for p in range(16):
            summed += emb[p, batch_X[:, p]]
        logits = summed @ W + b
        pred = logits.argmax(axis=1)
        correct += (pred == batch_y).sum()
    return correct / n

def train_model(emb, W, b, X, y, lr, epochs, batch, l2, rng):
    n, D = X.shape[0], emb.shape[2]
    C = W.shape[1]
    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            batch_X, batch_y = X[idx], y[idx]
            B = batch_X.shape[0]
            # forward
            summed = np.zeros((B, D), dtype=np.float32)
            for p in range(16):
                summed += emb[p, batch_X[:, p]]
            logits = summed @ W + b
            # loss gradient
            g_logits = softmax_cross_entropy_grad(logits, batch_y)  # (B, C)
            # gradients
            g_summed = g_logits @ W.T  # (B, D)
            g_W = summed.T @ g_logits + l2 * W  # (D, C)
            g_b = g_logits.sum(axis=0) + l2 * b  # (C,)
            g_emb = np.zeros_like(emb)
            for p in range(16):
                # accumulate gradient for each position
                np.add.at(g_emb[p], batch_X[:, p], g_summed)
            g_emb += l2 * emb
            # Adam update
            t += 1
            for param, grad, m, v in [(emb, g_emb, m_emb, v_emb),
                                      (W, g_W, m_W, v_W),
                                      (b, g_b, m_b, v_b)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert n == y.shape[0]
    # split last 20% for validation
    n_val = int(n * VAL_FRACTION)
    n_train = n - n_val
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_emb, best_W, best_b = None, None, None

    for D in EMBED_DIMS:
        for lr in LRS:
            # initialize
            emb = rng.normal(0, 1.0 / math.sqrt(D), size=(d, 256, D)).astype(np.float32)
            W = rng.normal(0, 1.0 / math.sqrt(D), size=(D, C)).astype(np.float32)
            b = np.zeros(C, dtype=np.float32)
            # train on training split
            train_model(emb, W, b, X_train, y_train, lr, EPOCHS, BATCH, L2, rng)
            # evaluate on validation split
            acc = evaluate(emb, W, b, X_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_params = (D, lr)
                best_emb, best_W, best_b = emb.copy(), W.copy(), b.copy()
                print(f"New best: D={D}, lr={lr}, val_acc={acc:.4f}", file=sys.stderr)

    print(f"Best hyperparams: D={best_params[0]}, lr={best_params[1]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # retrain on full data with best hyperparameters
    D, lr = best_params
    emb = rng.normal(0, 1.0 / math.sqrt(D), size=(d, 256, D)).astype(np.float32)
    W = rng.normal(0, 1.0 / math.sqrt(D), size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    train_model(emb, W, b, X, y, lr, EPOCHS, BATCH, L2, rng)

    # save weights: magic, d, D, C, then emb[d][256][D], W[D][C], b[C]
    magic = 0x454D4244  # "EMBD" in little-endian
    out = struct.pack("<4I", magic, d, D, C)
    out += best_emb.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = (float *)malloc(sizeof(float) * D);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(summed, 0, sizeof(float) * D);
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 256 + xi[p]) * D;
            for (int j = 0; j < D; j++) summed[j] += e[j];
        }
        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int j = 0; j < D; j++) acc += summed[j] * W[(long)j * C + c];
            scores[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```