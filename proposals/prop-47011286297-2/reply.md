```hypothesis
Family: label-emb-mlp (embedding MLP). Learns a 16-dim embedding per feature value (256 per column), then a 64-unit ReLU hidden layer. Should beat label-linear because Adult has high-cardinality categoricals where embeddings capture similarity and reduce dimensionality; the hidden layer models interactions. If dev accuracy ≤ 0.855, the added complexity is not justified.
```

```python
"""label-emb-mlp: embedding + one hidden ReLU layer for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  int32 magic=0x454D4244, d, E, H, C
  float32 emb[d][256][E]
  float32 W1[d*E][H], b1[H]
  float32 W2[H][C], b2[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
E = 16          # embedding dim per feature
H = 64          # hidden units
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-5, 1e-4]
BATCH = 256
EPOCHS = 30
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_step(X, y, emb, W1, b1, W2, b2, lr, l2):
    n = X.shape[0]
    # forward
    x_emb = emb[X]                     # (n, d, E)
    x_flat = x_emb.reshape(n, -1)      # (n, d*E)
    h_pre = x_flat @ W1 + b1           # (n, H)
    h = np.maximum(h_pre, 0)
    logits = h @ W2 + b2               # (n, C)
    # softmax + cross-entropy gradient
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # backward
    g_W2 = h.T @ probs + l2 * W2
    g_b2 = probs.sum(axis=0)
    g_h = probs @ W2.T
    g_h[h_pre <= 0] = 0.0
    g_W1 = x_flat.T @ g_h + l2 * W1
    g_b1 = g_h.sum(axis=0)
    g_x_flat = g_h @ W1.T
    g_emb = g_x_flat.reshape(n, -1, E)
    # update
    W2 -= lr * g_W2
    b2 -= lr * g_b2
    W1 -= lr * g_W1
    b1 -= lr * g_b1
    # embedding update via scatter-add
    for j in range(X.shape[1]):
        np.add.at(emb[j], X[:, j], g_emb[:, j])
    emb -= lr * (l2 * emb)  # weight decay on embeddings
    return -np.log(probs[np.arange(n), y] + 1e-12).mean()


def evaluate(X, y, emb, W1, b1, W2, b2):
    x_emb = emb[X]
    x_flat = x_emb.reshape(X.shape[0], -1)
    h = np.maximum(x_flat @ W1 + b1, 0)
    logits = h @ W2 + b2
    return accuracy(y, logits.argmax(axis=1))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    val_size = int(n * VAL_FRAC)
    tr_idx, val_idx = np.arange(n - val_size), np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_weights = -1, None, None

    for lr in LR_GRID:
        for l2 in L2_GRID:
            # init
            emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
            W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
            b1 = np.zeros(H, np.float32)
            W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
            b2 = np.zeros(C, np.float32)

            for _ in range(EPOCHS):
                order = rng.permutation(len(X_tr))
                for s in range(0, len(X_tr), BATCH):
                    idx = order[s:s + BATCH]
                    train_step(X_tr[idx], y_tr[idx], emb, W1, b1, W2, b2, lr, l2)

            val_acc = evaluate(X_val, y_val, emb, W1, b1, W2, b2)
            if val_acc > best_acc:
                best_acc = val_acc
                best_params = (lr, l2)
                best_weights = (emb.copy(), W1.copy(), b1.copy(), W2.copy(), b2.copy())

    # retrain on full data with best params
    lr, l2 = best_params
    emb, W1, b1, W2, b2 = best_weights
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            train_step(X[idx], y[idx], emb, W1, b1, W2, b2, lr, l2)

    # pack weights
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<5i", magic, d, E, H, C)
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
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_flat = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* embed */
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(x_flat + (long)j * E, e, sizeof(float) * E);
        }
        /* hidden layer */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_flat[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        /* output */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```