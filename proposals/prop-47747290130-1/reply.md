```hypothesis
Family: label-embed-mlp. Learns shared byte embeddings (size E) across all 16 positions, then a two-layer MLP (hidden size H, ReLU). Distributed representations should capture character similarities and generalize better than one-hot linear models, potentially beating the strong n-gram baseline (label-kn, 0.5157 dev accuracy). If dev accuracy stays below 0.51, the task likely requires explicit n-gram counting or longer-range dependencies than 16 bytes.
```

```python
"""label-embed-mlp: shared byte embeddings + 2-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Grid-searches E,H on last 20% tuning split,
then trains on all data. Exports: magic 0x454D4244, d,E,H,C; float32 embed[256*E], W1[16*E*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
GRID_E = [16, 32, 64]
GRID_H = [64, 128, 256]
TUNE_EPOCHS = 5
FINAL_EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x): return np.maximum(x, 0)

def softmax_cross_entropy_grad(logits, y):
    """Return dlogits = (softmax - one_hot) / N, and loss."""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def train_eval(X_tr, y_tr, X_val, y_val, E, H, epochs, seed):
    C = 65
    d = 16
    rng = np.random.default_rng(seed)
    # params
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d*E, H)) * math.sqrt(6.0 / (d*E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_tr.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y[idx]
            # forward
            e = emb[xb]                    # (B, d, E)
            flat = e.reshape(len(idx), -1) # (B, d*E)
            h_pre = flat @ W1 + b1
            h = relu(h_pre)
            logits = h @ W2 + b2
            # loss grad
            dlogits = softmax_cross_entropy_grad(logits, yb)
            # backward
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(0)
            dh = dlogits @ W2.T
            dh_pre = dh * (h_pre > 0)
            dW1 = flat.T @ dh_pre + L2 * W1
            db1 = dh_pre.sum(0)
            dflat = dh_pre @ W1.T
            demb = dflat.reshape(len(idx), d, E)
            # embedding gradient: accumulate per byte value
            demb_acc = np.zeros_like(emb)
            for j in range(d):
                np.add.at(demb_acc, xb[:, j], demb[:, j])
            demb_acc += L2 * emb
            grads = [demb_acc, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    e = emb[X_val]
    flat = e.reshape(len(X_val), -1)
    h = relu(flat @ W1 + b1)
    logits = h @ W2 + b2
    pred = logits.argmax(1)
    acc = (pred == y_val).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc, best_E, best_H, best_params = -1, 32, 128, None
    for E in GRID_E:
        for H in GRID_H:
            acc, params = train_eval(X_tr, y_tr, X_val, y_val, E, H, TUNE_EPOCHS, SEED)
            if acc > best_acc:
                best_acc, best_E, best_H, best_params = acc, E, H, params
    # final training on all data
    _, best_params = train_eval(X, y, X_val[:1], y_val[:1], best_E, best_H, FINAL_EPOCHS, SEED)
    emb, W1, b1, W2, b2 = best_params
    # pack weights
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<5i", magic, d, best_E, best_H, C)
    body = (emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index.
 * Weights format: magic 0x454D4244, int32 d,E,H,C; float32 embed[256*E], W1[d*E*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L*(256*E + d*E*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + 256*E;
    const float *b1 = W1 + d*E*H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_pre = malloc(H * sizeof(float));
    float *h = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h_pre = b1
        memcpy(h_pre, b1, H * sizeof(float));
        // accumulate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            const float *w = W1 + j * E * H;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * w[v*H + u];
                h_pre[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) h[u] = h_pre[u] > 0 ? h_pre[u] : 0.0f;
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u*C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```