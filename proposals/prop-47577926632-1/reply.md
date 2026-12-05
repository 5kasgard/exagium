```hypothesis
Family: label-embed (character embeddings + positional embeddings + 1-hidden-layer MLP).
Why: Embeddings generalize across similar characters (e.g., vowels) and positions, capturing sub-n-gram structure that Kneser-Ney misses. The factorized representation is compact and fast: 16*D adds + small MLP per item.
Failure: If dev accuracy <= 0.5157 (Kneser-Ney) or CPU cost exceeds label-linear by >2x.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed seed for determinism
SEED = 1
# Hyperparameter grid for tuning split (last 20% of train)
GRID = [
    {"D": 16, "H": 32, "LR": 1e-3},
    {"D": 16, "H": 64, "LR": 1e-3},
    {"D": 32, "H": 32, "LR": 1e-3},
    {"D": 32, "H": 64, "LR": 1e-3},
    {"D": 32, "H": 64, "LR": 3e-3},
    {"D": 64, "H": 64, "LR": 1e-3},
]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 5
TUNE_FRAC = 0.2  # last 20%

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(D, H, C, rng):
    embed = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    pos_embed = (rng.normal(0, 0.01, (16, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return embed, pos_embed, W1, b1, W2, b2

def forward(X, embed, pos_embed, W1, b1, W2, b2):
    n = X.shape[0]
    emb_sum = embed[X].sum(axis=1) + pos_embed.sum(axis=0)
    h = emb_sum @ W1 + b1
    h = np.maximum(h, 0)
    logits = h @ W2 + b2
    return logits, h, emb_sum

def loss_and_grad(X, y, embed, pos_embed, W1, b1, W2, b2, L2):
    n = X.shape[0]
    logits, h, emb_sum = forward(X, embed, pos_embed, W1, b1, W2, b2)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    ce = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    reg = L2 * (np.sum(embed**2) + np.sum(pos_embed**2) + np.sum(W1**2) + np.sum(W2**2))
    loss = ce + reg
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    dW2 = h.T @ dlogits + 2 * L2 * W2
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ W2.T
    dh[h <= 0] = 0
    dW1 = emb_sum.T @ dh + 2 * L2 * W1
    db1 = dh.sum(axis=0)
    demb_sum = dh @ W1.T
    dembed = np.zeros_like(embed)
    dpos_embed = np.zeros_like(pos_embed)
    for j in range(16):
        idx = X[:, j]
        np.add.at(dembed, idx, demb_sum)
        dpos_embed[j] += demb_sum.sum(axis=0)
    dembed += 2 * L2 * embed
    dpos_embed += 2 * L2 * pos_embed
    return loss, (dembed, dpos_embed, dW1, db1, dW2, db2)

def train_split(X, y, idx, params, cfg, rng, max_epochs):
    embed, pos_embed, W1, b1, W2, b2 = params
    n = len(idx)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(max_epochs, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[order[s:s+BATCH]]
            Xb, yb = X[batch_idx], y[batch_idx]
            loss, grads = loss_and_grad(Xb, yb, embed, pos_embed, W1, b1, W2, b2, L2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= cfg["LR"] * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_acc(X, y, params):
    embed, pos_embed, W1, b1, W2, b2 = params
    logits, _, _ = forward(X, embed, pos_embed, W1, b1, W2, b2)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    split = int(n * (1 - TUNE_FRAC))
    train_idx = np.arange(split)
    tune_idx = np.arange(split, n)
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    for cfg in GRID:
        D, H = cfg["D"], cfg["H"]
        params = init_params(D, H, C, rng)
        params = train_split(X, y, train_idx, params, cfg, rng, TUNE_EPOCHS)
        acc = eval_acc(X[tune_idx], y[tune_idx], params)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
    # Retrain on all data with best config
    rng = np.random.default_rng(SEED)
    params = init_params(best_cfg["D"], best_cfg["H"], C, rng)
    params = train_split(X, y, np.arange(n), params, best_cfg, rng, MAX_EPOCHS)
    embed, pos_embed, W1, b1, W2, b2 = params
    magic = 0x454D4244
    out = struct.pack("<5i", magic, d, best_cfg["D"], best_cfg["H"], C)
    out += embed.astype("<f4").tobytes()
    out += pos_embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256 || D < 1 || H < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * D + (long)16 * D + (long)D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * D;
    const float *pos_embed = p; p += 16 * D;
    const float *W1 = p; p += (long)D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < D; u++) emb_sum[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * D;
            const float *pe = pos_embed + (long)j * D;
            for (int u = 0; u < D; u++) emb_sum[u] += e[u] + pe[u];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int u = 0; u < D; u++) sum += emb_sum[u] * W1[(long)u * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(emb_sum); free(hidden); free(logits);
    return 0;
}
```