```hypothesis
Family: label-fnn (feedforward neural net with position-specific embeddings).
Why: Character-level LM benefits from dense embeddings capturing semantic similarity (e.g., vowels, punctuation) and a hidden layer modeling non-linear n-gram interactions. Fixed 16-byte context allows full positional embedding tables. Beats Kneser-Ney by generalizing across unseen n-grams via continuous representations.
Failure signal: Dev accuracy ≤ 0.5157 (label-kn) or CPU cost > 2× label-linear.
```

```python
"""Feedforward net with per-position embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic=0x464E4E31 ('FNN1'), d, E, H, C (int32)
  embed[d][256][E] (float32), W1[(d*E)][H], b1[H], W2[H][C], b2[C] (float32)
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all."""
import json, math, struct, sys

import numpy as np

# Grid searched on tuning split (last 20% of train.in)
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CONFIGS = [(16, 32), (32, 64), (32, 128)]  # (E, H) pairs to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, E, H, C):
    embed, W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        idx = slice(s, min(s + 1024, n))
        xb = X[idx]
        z = np.zeros((xb.shape[0], d * E), np.float32)
        for j in range(d):
            z[:, j*E:(j+1)*E] = embed[j, xb[:, j]]
        h = np.maximum(z @ W1 + b1, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(1)
        correct += (pred == y[idx]).sum()
    return correct / n


def train_config(X_tr, y_tr, X_val, y_val, d, E, H, C, rng):
    k = d * E
    # init
    embed = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            z = np.zeros((len(yb), k), np.float32)
            for j in range(d):
                z[:, j*E:(j+1)*E] = embed[j, xb[:, j]]
            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            # softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            g2 = probs.astype(np.float32)
            gW2 = h.T @ g2 + L2 * W2
            gb2 = g2.sum(0)
            gh = g2 @ W2.T
            gh *= (a1 > 0)
            gW1 = z.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            gz = gh @ W1.T
            gembed = np.zeros_like(embed)
            for j in range(d):
                gj = gz[:, j*E:(j+1)*E]
                np.add.at(gembed[j], xb[:, j], gj)
            gembed += L2 * embed
            grads = [gembed, gW1, gb1, gW2, gb2]
            # Adam update
            t = 1  # simplified: constant step count per batch
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]

    # split tuning (last 20%)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_cfg = -1, None, None
    for E, H in CONFIGS:
        params = train_config(X_tr, y_tr, X_val, y_val, d, E, H, C, rng)
        acc = accuracy(params, X_val, y_val, d, E, H, C)
        if acc > best_acc:
            best_acc, best_params, best_cfg = acc, params, (E, H)

    # retrain on all data with best config
    E, H = best_cfg
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params = train_config(X, y, X[:1], y[:1], d, E, H, C, rng)  # dummy val
    embed, W1, b1, W2, b2 = final_params

    # write weights
    magic, d, E, H, C = 0x464E4E31, d, E, H, C
    header = struct.pack("<5i", magic, d, E, H, C)
    body = (embed.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Feedforward net with per-position embeddings + one ReLU layer.
 * ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x464E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t embed_sz = (size_t)d * 256 * E;
    size_t W1_sz = (size_t)d * E * H;
    size_t W2_sz = (size_t)H * C;
    size_t total_floats = embed_sz + W1_sz + H + W2_sz + C;
    if (nw != 20 + (long)total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + embed_sz;
    const float *b1 = W1 + W1_sz;
    const float *W2 = b1 + H;
    const float *b2 = W2 + W2_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* embedding lookup */
        for (int j = 0; j < d; j++) {
            const float *src = embed + ((size_t)j * 256 + xi[j]) * E;
            memcpy(z + j * E, src, E * sizeof(float));
        }
        /* hidden layer: h = ReLU(z @ W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += z[v] * W1[(size_t)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }
        /* argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```