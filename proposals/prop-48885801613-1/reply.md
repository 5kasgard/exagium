```hypothesis
Family: label-embmlp (positional embeddings + one ReLU layer).  
Why: Character-level language modeling benefits from position-specific byte embeddings (capturing positional n-gram statistics) followed by a small non-linear layer. This adds only ~50k parameters vs. label-linear's ~266k, reducing overfitting on 24k training items while modeling interactions beyond linear.  
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-linear by >2×, the family does not meet the goal.
```

```python
"""label-embmlp: positional byte embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x454D4231, d, E, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 8        # embedding dimension per position
H = 64       # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_grad(logits, targets):
    # logits: (B, C), targets: (B,) int
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)

def evaluate(X, y, emb, W1, b1, W2, b2):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        idx = slice(s, min(s+1024, n))
        xb, yb = X[idx], y[idx]
        # embed
        h = b1.copy()
        for j in range(xb.shape[1]):
            h += emb[j, xb[:, j]] @ W1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def train_model(X, y, emb, W1, b1, W2, b2, rng, epochs, batch, lr, l2):
    n, d = X.shape
    C = W2.shape[1]
    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # forward
            h = b1.copy()
            for j in range(d):
                h += emb[j, xb[:, j]] @ W1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # gradient
            g = softmax_grad(logits, yb)                 # (B, C)
            gh = g @ W2.T                                 # (B, H)
            gh *= (h > 0)                                 # ReLU backprop
            # param gradients
            g_emb = np.zeros_like(emb)                    # (d, 256, E)
            for j in range(d):
                # gh: (B, H), W1: (E, H) -> g_emb[j, xb[:,j]]: (B, E)
                # accumulate: g_emb[j, v] += sum_{i: xb[i,j]==v} gh[i] @ W1.T
                # vectorized via scatter-add
                np.add.at(g_emb[j], xb[:, j], gh @ W1.T)
            g_W1 = np.zeros_like(W1)
            for j in range(d):
                # emb[j, xb[:,j]]: (B, E), gh: (B, H) -> g_W1 += (E, B) @ (B, H)
                g_W1 += emb[j, xb[:, j]].T @ gh
            g_W1 += l2 * W1
            g_b1 = gh.sum(axis=0)
            g_W2 = h_relu.T @ g + l2 * W2
            g_b2 = g.sum(axis=0)
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    # split tuning (last 20%)
    n = X.shape[0]
    tune_n = n // 5
    tr_X, tr_y = X[:-tune_n], y[:-tune_n]
    tu_X, tu_y = X[-tune_n:], y[-tune_n:]
    rng = np.random.default_rng(SEED)
    # grid search on tuning split (small grid for speed)
    best_acc, best_params = -1, None
    for (E_cand, H_cand) in [(4,32), (8,64), (16,128)]:
        emb = (rng.uniform(-1, 1, (d, 256, E_cand)) * math.sqrt(6.0 / E_cand)).astype(np.float32)
        W1 = (rng.uniform(-1, 1, (E_cand, H_cand)) * math.sqrt(6.0 / E_cand)).astype(np.float32)
        b1 = np.zeros(H_cand, np.float32)
        W2 = (rng.uniform(-1, 1, (H_cand, C)) * math.sqrt(6.0 / H_cand)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / tr_X.shape[0]))
        train_model(tr_X, tr_y, emb, W1, b1, W2, b2, rng, epochs, BATCH, LR, L2)
        acc = evaluate(tu_X, tu_y, emb, W1, b1, W2, b2)
        if acc > best_acc:
            best_acc, best_params = acc, (E_cand, H_cand, emb, W1, b1, W2, b2)
    E, H, emb, W1, b1, W2, b2 = best_params
    # retrain on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    train_model(X, y, emb, W1, b1, W2, b2, rng, epochs, BATCH, LR, L2)
    # precompute T[j][v] = emb[j][v] @ W1  (d, 256, H)
    T = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        T[j] = emb[j] @ W1
    # export
    out = struct.pack("<5i", 0x454D4231, d, E, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: 1 byte class index.
 * Weights format: magic 0x454D4231, d, E, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(h, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) h[u] += t[u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            for (int c = 0; c < C; c++) s[c] += hu * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```