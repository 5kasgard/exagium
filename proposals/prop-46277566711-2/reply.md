```hypothesis
We propose a factorized linear model (label-embed) that learns low-rank embeddings per position during training, then expands to a full linear model for inference. This reduces effective parameters during training, improving generalization, while keeping inference identical to label-linear (same cost). We expect higher accuracy than label-linear on dev. If accuracy does not improve, it indicates the low-rank constraint is too restrictive or optimization fails.
```
```python
"""Factorized linear model (label-embed) for fixed-size byte items.
Learns per-position embeddings (256 x E) and a shared output layer (E*16 -> C),
then expands to a full linear table for fast inference.
Deterministic, single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_E = [16, 32, 64, 128]   # embedding sizes to try on tuning split
TUNE_EPOCHS = 20                   # epochs for quick tuning
FINAL_EPOCHS = 100                 # epochs for final training (capped by SAMPLES/n)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, C, E, rng):
    # embeddings: (d, 256, E)
    fan_in = 256
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    # output weights: (d*E, C)
    fan_in = E
    Wout = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    bout = np.zeros(C, np.float32)
    return emb, Wout, bout

def forward(X, emb, Wout, bout):
    n, d = X.shape
    E = emb.shape[2]
    # gather embeddings: for each position, shape (n, E)
    embs = np.empty((n, d * E), np.float32)
    for j in range(d):
        embs[:, j*E:(j+1)*E] = emb[j, X[:, j]]
    logits = embs @ Wout + bout
    return logits, embs

def loss_grad(logits, y):
    n = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def train_epoch(X, y, emb, Wout, bout, state, t, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, embs = forward(xb, emb, Wout, bout)
        g = loss_grad(logits, yb)                     # (batch, C)
        dWout = embs.T @ g + L2 * Wout
        dbout = g.sum(0)
        dembs = g @ Wout.T                            # (batch, d*E)
        d, E = emb.shape[0], emb.shape[2]
        demb = np.zeros_like(emb)
        for j in range(d):
            demb[j, xb[:, j]] += dembs[:, j*E:(j+1)*E]
        demb += L2 * emb
        grads = [demb, dWout, dbout]
        t += 1
        for p, gr, (m, v) in zip([emb, Wout, bout], grads, state):
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return t

def accuracy(X, y, emb, Wout, bout):
    logits, _ = forward(X, emb, Wout, bout)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, d, C, E, epochs, seed):
    rng = np.random.default_rng(seed)
    emb, Wout, bout = init_params(d, C, E, rng)
    state = [(np.zeros_like(emb), np.zeros_like(emb)),
             (np.zeros_like(Wout), np.zeros_like(Wout)),
             (np.zeros_like(bout), np.zeros_like(bout))]
    t = 0
    for _ in range(epochs):
        t = train_epoch(X, y, emb, Wout, bout, state, t, rng)
    return emb, Wout, bout

def expand_to_linear(emb, Wout, bout, d, C, E):
    """Compute full linear table T (d, 256, C) and bias b1 = bout."""
    T = np.empty((d, 256, C), np.float32)
    for j in range(d):
        T[j] = emb[j] @ Wout[j*E:(j+1)*E]
    return T, bout

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_val = n // 5
    tr_idx = np.arange(n - n_val)
    val_idx = np.arange(n - n_val, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # quick tuning
    best_E, best_acc = None, -1.0
    for E in CANDIDATE_E:
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
        epochs = min(epochs, TUNE_EPOCHS)
        emb, Wout, bout = train_model(X_tr, y_tr, d, C, E, epochs, SEED + E)
        acc = accuracy(X_val, y_val, emb, Wout, bout)
        if acc > best_acc:
            best_acc, best_E = acc, E

    # final training on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    emb, Wout, bout = train_model(X, y, d, C, best_E, epochs, SEED + best_E + 1000)
    T, b1 = expand_to_linear(emb, Wout, bout, d, C, best_E)

    # write weights in label-linear format (H=0)
    W = C
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```