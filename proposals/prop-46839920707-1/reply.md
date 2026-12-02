```hypothesis
Family: label-emb-linear (positional byte embeddings + linear head).
Why: The 16-byte context has strong positional patterns; one-hot linear (label-linear) uses 16*256=4096 input features but cannot share statistics across positions. Learned embeddings (e.g. 8-dim per position) reduce parameters to 16*256*8 + 16*8*65 ≈ 41k, act as a factorised weight matrix, and should generalise better on this small dataset.
Failure: If dev accuracy ≤ 0.3375 (label-linear) or inference cost exceeds label-linear by >20%.
```

```python
"""label-emb-linear: positional byte embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Hyper-parameter E (embedding dim) chosen on last 20% of train.in (file order), then retrained on all data.
Export format (little-endian):
  int32 magic=0x454D424C, d=16, E, C=65
  float32 emb[d][256][E]          (d*256*E)
  float32 W[d*E][C]               (d*E*C)
  float32 b[C]                    (C)
"""
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameters (except E which is tuned)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E_CANDIDATES = (4, 8, 16)  # embedding dimensions to try on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_once(X, y, d, C, E, rng, epochs):
    """Train embeddings + linear for given epochs, return (emb, W, b)."""
    n = X.shape[0]
    # emb: (d, 256, E)
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)
    W = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward: embed and flatten
            # xb: (batch, d) -> for each position j, gather emb[j, xb[:, j], :] -> (batch, d, E)
            # flatten to (batch, d*E)
            batch = xb.shape[0]
            flat = np.empty((batch, d * E), np.float32)
            for j in range(d):
                flat[:, j * E:(j + 1) * E] = emb[j, xb[:, j]]
            logits = flat @ W + b
            g = softmax_grad(logits, yb)  # (batch, C)
            # gradients
            grad_W = flat.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grad_emb = np.zeros_like(emb)
            # backprop through embedding lookup
            # g_emb_flat = g @ W.T  (batch, d*E)
            g_emb_flat = g @ W.T
            for j in range(d):
                gj = g_emb_flat[:, j * E:(j + 1) * E]  # (batch, E)
                # scatter-add into grad_emb[j, xb[:, j], :]
                np.add.at(grad_emb[j], xb[:, j], gj)
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return emb, W, b


def evaluate(X, y, emb, W, b):
    n = X.shape[0]
    d, E = emb.shape[0], emb.shape[2]
    correct = 0
    for s in range(0, n, BATCH):
        xb, yb = X[s:s + BATCH], y[s:s + BATCH]
        batch = xb.shape[0]
        flat = np.empty((batch, d * E), np.float32)
        for j in range(d):
            flat[:, j * E:(j + 1) * E] = emb[j, xb[:, j]]
        logits = flat @ W + b
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    val_start = int(0.8 * n)
    X_tr, y_tr = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # Tune E on validation split
    best_E, best_acc = E_CANDIDATES[0], -1.0
    for E in E_CANDIDATES:
        rng = np.random.default_rng(SEED * 1000 + E)
        emb, W, b = train_once(X_tr, y_tr, d, C, E, rng, epochs)
        acc = evaluate(X_val, y_val, emb, W, b)
        if acc > best_acc:
            best_acc, best_E = acc, E

    # Retrain on full data with best_E
    rng = np.random.default_rng(SEED)
    emb, W, b = train_once(X, y, d, C, best_E, rng, epochs)

    # Pack weights
    magic = 0x454D424C  # 'EMBL'
    header = struct.pack("<4i", magic, d, best_E, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-linear inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes. Output = 1 byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d=16, E, C=65
 *   float32 emb[d][256][E]
 *   float32 W[d*E][C]
 *   float32 b[C]
 */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C != 65 || E <= 0 || E > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            const float *w = W + (long)j * E * C;
            for (int u = 0; u < E; u++) {
                float eu = e[u];
                for (int c = 0; c < C; c++) acc[c] += eu * w[(long)u * C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```