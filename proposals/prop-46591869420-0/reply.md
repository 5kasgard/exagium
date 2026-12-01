```hypothesis
Family: label-emb (per-feature embeddings + linear).
Why: The 14 byte features (ordinal quantiles, categorical indices) benefit from low-rank factorization; embeddings share strength across categories and capture ordinal similarity, improving over label-linear's one-hot/z-score linear model while keeping inference fast (lookup + dot product). 
Failure: dev accuracy ≤ 0.8524 or instructions/item ≥ label-linear (719).
```

```python
"""label-emb: per-feature embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameter E (embedding dim) chosen on last 20% of train.in (file order),
then final model trained on all data. Adam lr=3e-3, L2=1e-4, batch=64,
epochs=min(100, ceil(600000/n)). Weights: magic 0x454D424C, d, E, C;
float32 emb[d][256][E], W_out[E][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Tuning candidates for embedding dimension
E_CANDIDATES = [4, 8, 16, 32]
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(E, X_tr, y_tr, X_val, y_val, epochs, rng):
    n, d = X_tr.shape
    C = 2
    # Initialize parameters
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W_out = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / (E + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [emb, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        acc = np.zeros((batch, E), np.float32)
        for j in range(d):
            acc += emb[j, Xb[:, j]]
        logits = acc @ W_out + b_out
        return acc, logits

    def loss_grad(logits, yb):
        # logits: (batch, C), yb: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        probs /= len(yb)
        return probs.astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            acc, logits = forward(Xb)
            g = loss_grad(logits, yb)  # (batch, C)
            # Gradients
            gW_out = acc.T @ g + L2 * W_out
            gb_out = g.sum(0)
            gacc = g @ W_out.T  # (batch, E)
            gemb = np.zeros_like(emb)
            for j in range(d):
                # For each feature, accumulate gradient for the used indices
                np.add.at(gemb[j], Xb[:, j], gacc)
            gemb += L2 * emb
            grads = [gemb, gW_out, gb_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Validation accuracy
    acc_val, logits_val = forward(X_val)
    preds = logits_val.argmax(axis=1)
    return (preds == y_val).mean(), params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    # Tuning on validation split (last 20%)
    rng = np.random.default_rng(SEED)
    tune_epochs = 10
    best_E, best_acc = E_CANDIDATES[0], -1.0
    for E in E_CANDIDATES:
        rng_tune = np.random.default_rng(SEED + E)
        acc, _ = train_eval(E, X_tr, y_tr, X_val, y_val, tune_epochs, rng_tune)
        if acc > best_acc:
            best_acc, best_E = acc, E

    # Final training on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_final = np.random.default_rng(SEED)
    _, (emb, W_out, b_out) = train_eval(best_E, X_all, y_all, X_val, y_val, epochs, rng_final)

    # Write weights
    magic = 0x454D424C  # 'LBME'
    out = struct.pack("<4i", magic, d, best_E, C)
    out += emb.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte (class index).
 * Weights: magic 0x454D424C, d, E, C; float32 emb[d][256][E], W_out[E][C], b_out[C]. */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || E < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W_out = emb + (long)d * 256 * E;
    const float *b_out = W_out + (long)E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int e_idx = 0; e_idx < E; e_idx++) acc[e_idx] += e[e_idx];
        }
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int e_idx = 0; e_idx < E; e_idx++) {
            float a = acc[e_idx];
            if (a != 0.0f) {
                const float *w = W_out + (long)e_idx * C;
                for (int c = 0; c < C; c++) scores[c] += a * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```