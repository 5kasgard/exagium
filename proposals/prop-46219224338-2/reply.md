```hypothesis
Family: label-emb-mlp (shared byte embeddings + one ReLU hidden layer).
Why: The 16-byte context benefits from shared embeddings across positions (reducing parameters vs per-position tables) and a hidden layer captures non-linear interactions. This should exceed label-linear (0.3375) accuracy while keeping inference cheap (sum of 16 embeddings + two small matmuls).
Failure: If dev accuracy ≤ 0.3375 or inference cost exceeds label-linear by >20%.
```
```python
"""label-emb-mlp: shared byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embed[256, E] -> sum over 16 positions -> ReLU(E->H) -> linear(H->65).
Hyperparameters (E, H) chosen on last 20% of train.in (tuning split), then trained on all train."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
SAMPLES = 600000  # same as label-linear for epoch budget

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> gradient dL/dlogits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def train_model(X, y, E, H, C, rng, epochs, batch_size):
    N, d = X.shape  # d == 16
    # parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = order[s:s + batch_size]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]
            # forward
            # sum embeddings over 16 positions
            h = np.zeros((B, E), np.float32)
            for j in range(d):
                h += embed[xb[:, j]]
            a = h @ W1 + b1
            h_relu = np.maximum(a, 0)
            logits = h_relu @ W2 + b2
            # loss gradient
            g = softmax_cross_entropy_grad(logits, yb)  # (B, C)
            # backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh_relu = g @ W2.T
            gh = gh_relu * (a > 0)
            grad_W1 = h.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            # embed gradient: for each position, add gh for those examples
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                np.add.at(grad_embed, xb[:, j], gh)
            grad_embed += L2 * embed
            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16
    N = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * N)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    # small grid search on tuning split
    best_acc, best_params, best_cfg = -1, None, None
    for E, H in [(32, 32), (32, 64), (64, 64), (64, 128)]:
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
        params = train_model(X_train, y_train, E, H, C, rng, epochs, BATCH)
        # evaluate on validation
        embed, W1, b1, W2, b2 = params
        h = np.zeros((X_val.shape[0], E), np.float32)
        for j in range(d):
            h += embed[X_val[:, j]]
        h_relu = np.maximum(h @ W1 + b1, 0)
        logits = h_relu @ W2 + b2
        preds = logits.argmax(axis=1)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc, best_params, best_cfg = acc, params, (E, H)
    print(f"chosen E={best_cfg[0]}, H={best_cfg[1]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # retrain on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    final_params = train_model(X, y, best_cfg[0], best_cfg[1], C, rng, epochs, BATCH)
    embed, W1, b1, W2, b2 = final_params
    E, H = best_cfg
    # write weights: magic, d, E, H, C, then embed[256,E], W1[E,H], b1[H], W2[H,C], b2[C]
    magic = 0x454D424C  # 'LBME' little-endian
    out = struct.pack("<5i", magic, d, E, H, C)
    out += embed.astype("<f4").tobytes()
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
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weight format (little-endian):
 *   int32 magic=0x454D424C, d=16, E, H, C=65
 *   float32 embed[256][E]
 *   float32 W1[E][H], b1[H]
 *   float32 W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weight dims\n"); return 3; }
    long expected = 20L
        + 256L * E
        + (long)E * H + H
        + (long)H * C + C;
    if (nw != 4 * expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + 256L * E;
    const float *b1 = W1 + (long)E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *h_relu = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            for (int e_idx = 0; e_idx < E; e_idx++) h[e_idx] += e[e_idx];
        }
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int e_idx = 0; e_idx < E; e_idx++) sum += h[e_idx] * W1[(long)e_idx * H + u];
            h_relu[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h_relu[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```