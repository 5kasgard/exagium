```hypothesis
A three-layer MLP with per-position embeddings (label-mlp3l) should capture longer-range character dependencies better than fixed-order n-grams. The first layer learns 16 position-specific embeddings (256→H1), then two ReLU hidden layers (H1→H2→65) model non-linear interactions. This exceeds Kneser-Ney's fixed context modeling while staying fast: inference is three dense matrix-vector multiplies after embedding lookup. If dev accuracy ≤0.5157 or CPU cost exceeds label-kn, the hypothesis fails.
```

```python
"""Three-layer MLP with per-position embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses H1,H2,lr on last 20% of train.in,
then retrains on all data. Exports binary: magic 0x4D4C5033, d,H1,H2,C;
float32 E[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS = 50
L2 = 1e-4
LR_GRID = [3e-3, 1e-3, 5e-4]
H1_GRID = [256, 128, 512]
H2_GRID = [128, 64, 256]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, H1, H2, C, rng):
    E = [(rng.uniform(-1, 1, (256, H1)) * math.sqrt(6.0 / 256)).astype(np.float32) for _ in range(d)]
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return E, b1, W2, b2, W3, b3

def forward(Xb, E, b1, W2, b2, W3, b3):
    B = Xb.shape[0]
    h1 = np.tile(b1, (B, 1))
    for j, Ej in enumerate(E):
        h1 += Ej[Xb[:, j]]
    h1 = np.maximum(h1, 0, dtype=np.float32)
    h2 = h1 @ W2 + b2
    h2 = np.maximum(h2, 0, dtype=np.float32)
    logits = h2 @ W3 + b3
    return logits, h1, h2

def loss_grad(logits, y):
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def train_step(Xb, yb, params, state, lr, l2, t):
    E, b1, W2, b2, W3, b3 = params
    mE, mb1, mW2, mb2, mW3, mb3 = state[0]
    vE, vb1, vW2, vb2, vW3, vb3 = state[1]
    logits, h1, h2 = forward(Xb, E, b1, W2, b2, W3, b3)
    g = loss_grad(logits, yb)
    B = Xb.shape[0]
    # grad W3, b3
    gW3 = h2.T @ g + l2 * W3
    gb3 = g.sum(axis=0)
    # grad h2
    gh2 = g @ W3.T
    gh2[h2 == 0] = 0
    # grad W2, b2
    gW2 = h1.T @ gh2 + l2 * W2
    gb2 = gh2.sum(axis=0)
    # grad h1
    gh1 = gh2 @ W2.T
    gh1[h1 == 0] = 0
    # grad E, b1
    gE = [np.zeros_like(Ej) for Ej in E]
    for j in range(Xb.shape[1]):
        np.add.at(gE[j], Xb[:, j], gh1)
    for Ej, gEj in zip(E, gE):
        gEj += l2 * Ej
    gb1 = gh1.sum(axis=0)
    # Adam update
    grads = [gE, gb1, gW3, gb3, gW2, gb2]
    params_list = [E, b1, W3, b3, W2, b2]
    m_list = [mE, mb1, mW3, mb3, mW2, mb2]
    v_list = [vE, vb1, vW3, vb3, vW2, vb2]
    for i, (p, gr, m, v) in enumerate(zip(params_list, grads, m_list, v_list)):
        if isinstance(p, list):
            for k in range(len(p)):
                m[k] *= 0.9; m[k] += 0.1 * gr[k]
                v[k] *= 0.999; v[k] += 0.001 * gr[k] * gr[k]
                p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        else:
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return loss(logits, yb)

def loss(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()

def accuracy(X, y, params):
    logits, _, _ = forward(X, *params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(Xtr, ytr, Xval, yval, d, C, H1, H2, lr):
    rng = np.random.default_rng(SEED)
    params = init_params(d, H1, H2, C, rng)
    state = []
    for p in params:
        if isinstance(p, list):
            state.append([(np.zeros_like(x), np.zeros_like(x)) for x in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))
    n = Xtr.shape[0]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            t += 1
            train_step(Xtr[idx], ytr[idx], params, state, lr, L2, t)
    return accuracy(Xval, yval, params), params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    Xtr, ytr = X[:-val_size], y[:-val_size]
    Xval, yval = X[-val_size:], y[-val_size:]

    best_acc = -1
    best_params = None
    best_cfg = None
    for H1 in H1_GRID:
        for H2 in H2_GRID:
            for lr in LR_GRID:
                acc, params = train_model(Xtr, ytr, Xval, yval, d, C, H1, H2, lr)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_cfg = (H1, H2, lr)

    # retrain on all data with best config
    H1, H2, lr = best_cfg
    rng = np.random.default_rng(SEED)
    params = init_params(d, H1, H2, C, rng)
    state = []
    for p in params:
        if isinstance(p, list):
            state.append([(np.zeros_like(x), np.zeros_like(x)) for x in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            t += 1
            train_step(X[idx], y[idx], params, state, lr, L2, t)

    E, b1, W2, b2, W3, b3 = params
    magic = 0x4D4C5033
    out = struct.pack("<5i", magic, d, H1, H2, C)
    for Ej in E:
        out += Ej.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Three-layer MLP with per-position embeddings: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic 0x4D4C5033, int32 d,H1,H2,C;
 * float32 E[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C] */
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
    if (nw < 20 || hd[0] != 0x4D4C5033) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *b1 = E + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(h1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *ej = E + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += ej[u];
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0) h1[u] = 0;

        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```