```hypothesis
Family: label-posmlp (position-aware embedding MLP). Uses 16 position-specific embedding tables (256 x D) for the 16 context bytes, concatenates them, then a ReLU hidden layer of size H, and a linear output to 65 classes. Captures positional information and nonlinear interactions that n-grams miss at this context length. If dev accuracy ≤ 0.52, the hypothesis fails.
```

```python
"""Position-aware embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: 16 position-specific embedding tables (256 x D), concatenated -> ReLU(H) -> linear(65).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Exported weights: magic 0x504F534D, d=16, D, H, C=65; then float32 arrays in order:
emb[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 128
MAX_EPOCHS_SEARCH = 8
MAX_EPOCHS_FULL = 20
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-5]
D_GRID = [8, 16]
H_GRID = [64, 128]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_eval(X_tr, y_tr, X_va, y_va, D, H, lr, l2, epochs, rng):
    C = 65
    d = 16
    # embeddings: (d, 256, D)
    emb = (rng.uniform(-0.1, 0.1, (d, 256, D))).astype(np.float32)
    W1 = (rng.uniform(-0.1, 0.1, (d * D, H)) * math.sqrt(2.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-0.1, 0.1, (H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            # embeddings lookup: (B, d, D)
            e = emb[:, xb.T, :].transpose(1, 0, 2)  # (B, d, D)
            flat = e.reshape(BATCH, d * D)  # (B, d*D)
            h = flat @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            grad_W2 = h_relu.T @ probs
            grad_b2 = probs.sum(0)
            grad_h = probs @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = flat.T @ grad_h
            grad_b1 = grad_h.sum(0)
            # embedding gradients
            grad_flat = grad_h @ W1.T  # (B, d*D)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # grad_emb[j, xb[:, j], :] += grad_flat[:, j*D:(j+1)*D]
                # vectorized:
                idxs = xb[:, j]
                np.add.at(grad_emb[j], idxs, grad_flat[:, j*D:(j+1)*D])
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i == 0:  # embeddings: add L2
                    gr += l2 * p
                elif i in (1, 3):  # W1, W2
                    gr += l2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    e = emb[:, X_va.T, :].transpose(1, 0, 2)
    flat = e.reshape(-1, d * D)
    h = np.maximum(flat @ W1 + b1, 0)
    logits = h @ W2 + b2
    return accuracy(logits, y_va), params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_cfg = -1, None, None
    for D in D_GRID:
        for H in H_GRID:
            for lr in LR_GRID:
                for l2 in L2_GRID:
                    rng_search = np.random.default_rng(SEED + hash((D, H, lr, l2)) % 2**32)
                    acc, params = train_eval(X_tr, y_tr, X_va, y_va, D, H, lr, l2, MAX_EPOCHS_SEARCH, rng_search)
                    if acc > best_acc:
                        best_acc, best_params, best_cfg = acc, params, (D, H, lr, l2)
    # retrain on full data with best config
    D, H, lr, l2 = best_cfg
    rng_full = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, X, y, D, H, lr, l2, MAX_EPOCHS_FULL, rng_full)
    emb, W1, b1, W2, b2 = final_params
    # write weights
    magic = 0x504F534D  # 'POSM'
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header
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
/* Position-aware embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x504F534D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * D + (long)d * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < D; v++) sum += e[v] * W1[((long)j * D + v) * H + u];
                hidden[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) if (hidden[u] < 0.0f) hidden[u] = 0.0f;
        // output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = hidden[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) logits[c] += hu * w[c];
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(hidden); free(logits);
    return 0;
}
```