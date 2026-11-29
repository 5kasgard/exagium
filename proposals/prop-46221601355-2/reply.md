```hypothesis
Family: label-shared-embed-mlp (shared token embeddings + positional embeddings + one ReLU layer).
Why: The task is next-character prediction from 16-byte context. Label-linear uses per-position one-hot (no weight sharing), ignoring that the same characters appear at different positions. Sharing token embeddings across positions reduces parameters and captures character-level similarities, while learned positional embeddings retain order information. A small ReLU layer adds non-linearity for interactions. This should beat label-linear (0.3375) with similar or lower inference cost (only 256*E + 16*E + E*H + H*C parameters).
Failure signal: If dev accuracy ≤ 0.3375 or inference cost (Ir/item) exceeds label-linear by >20%, the hypothesis is wrong.
```

```python
"""label-shared-embed-mlp: shared token embeddings + positional embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid (searched on tuning split)
EMBED_DIMS = [16, 32, 64]
HIDDEN_SIZES = [0, 32, 64]   # 0 = linear
LRS = [1e-3, 3e-3]
SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (n, C), y: (n,) int
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs.astype(np.float32) / n

def train_model(X, y, C, E, H, lr, seed, epochs, batch, l2, verbose=False):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    # Parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos_embed = (rng.uniform(-1, 1, (d, E)) * math.sqrt(6.0 / d)).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [embed, pos_embed, W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [embed, pos_embed, W1, b1]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]
            # Forward
            # Sum embeddings: (bs, E)
            h = np.zeros((bs, E), np.float32)
            for j in range(d):
                h += embed[xb[:, j]] + pos_embed[j]
            if H:
                a = h @ W1 + b1
                hidden = np.maximum(a, 0)
                logits = hidden @ W2 + b2
            else:
                logits = h @ W1 + b1
            # Gradient
            g = softmax_cross_entropy_grad(logits, yb)
            grads = [np.zeros_like(p) for p in params]
            if H:
                # W2, b2
                grads[4] = hidden.T @ g + l2 * W2
                grads[5] = g.sum(0)
                # hidden grad
                gh = g @ W2.T
                # ReLU grad
                gh[a <= 0] = 0
                # W1, b1
                grads[2] = h.T @ gh + l2 * W1
                grads[3] = gh.sum(0)
                # h grad
                gh = gh @ W1.T
            else:
                grads[2] = h.T @ g + l2 * W1
                grads[3] = g.sum(0)
                gh = g @ W1.T
            # embed and pos_embed grads
            # gh is (bs, E) gradient w.r.t. h
            # For each position j, we add gh to embed[xb[:,j]] and pos_embed[j]
            # We accumulate using np.add.at for embed
            for j in range(d):
                np.add.at(grads[0], xb[:, j], gh)
                grads[1][j] += gh.sum(0)
            grads[0] += l2 * embed
            grads[1] += l2 * pos_embed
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

def evaluate(X, y, C, params, H):
    n, d = X.shape
    embed, pos_embed = params[0], params[1]
    if H:
        W1, b1, W2, b2 = params[2], params[3], params[4], params[5]
    else:
        W1, b1 = params[2], params[3]
    # Forward
    h = np.zeros((n, embed.shape[1]), np.float32)
    for j in range(d):
        h += embed[X[:, j]] + pos_embed[j]
    if H:
        hidden = np.maximum(h @ W1 + b1, 0)
        logits = hidden @ W2 + b2
    else:
        logits = h @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def pack_weights(params, d, H, C):
    # Magic: 0x53454D4C ('SEML' in little endian)
    magic = 0x53454D4C
    E = params[0].shape[1]
    # Flatten all params in order
    out = struct.pack("<5i", magic, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(n * (1 - TUNE_FRAC))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    best_acc = -1.0
    best_params = None
    best_cfg = None
    # Grid search
    for ei, E in enumerate(EMBED_DIMS):
        for hi, H in enumerate(HIDDEN_SIZES):
            for li, lr in enumerate(LRS):
                seed = SEED + ei * 100 + hi * 10 + li
                # Quick training for tuning (fewer epochs)
                tune_epochs = min(20, math.ceil(SAMPLES / len(X_train)))
                params = train_model(X_train, y_train, C, E, H, lr, seed, tune_epochs, BATCH, L2)
                acc = evaluate(X_val, y_val, C, params, H)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (E, H, lr)
                    best_params = params
    # Retrain on full data with best config
    E, H, lr = best_cfg
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    seed = SEED + 999  # fixed seed for final training
    final_params = train_model(X, y, C, E, H, lr, seed, final_epochs, BATCH, L2)
    # Pack and write
    out = pack_weights(final_params, d, H, C)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-shared-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index (0..64). */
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
    if (nw < 20 || hd[0] != 0x53454D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights header\n"); return 3; }
    size_t expected = 20;
    expected += 256 * E;          // embed
    expected += d * E;            // pos_embed
    if (H) {
        expected += E * H;        // W1
        expected += H;            // b1
        expected += H * C;        // W2
        expected += C;            // b2
    } else {
        expected += E * C;        // W1
        expected += C;            // b1
    }
    if (nw != (long)expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * E;
    const float *pos_embed = p; p += d * E;
    const float *W1 = p;
    const float *b1, *W2, *b2;
    if (H) {
        p += E * H;
        b1 = p; p += H;
        W2 = p; p += H * C;
        b2 = p;
    } else {
        p += E * C;
        b1 = p;
        W2 = NULL; b2 = NULL;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(E * sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // h = sum_j (embed[xi[j]] + pos_embed[j])
        memset(h, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            const float *pe = pos_embed + j * E;
            for (int eidx = 0; eidx < E; eidx++) h[eidx] += e[eidx] + pe[eidx];
        }
        if (H) {
            // hidden = ReLU(h @ W1 + b1)
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int eidx = 0; eidx < E; eidx++) sum += h[eidx] * W1[eidx * H + u];
                hidden[u] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[u * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = h @ W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int eidx = 0; eidx < E; eidx++) sum += h[eidx] * W1[eidx * C + c];
                logits[c] = sum;
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(hidden); free(logits);
    return 0;
}
```