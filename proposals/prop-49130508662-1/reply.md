```hypothesis
We propose label-embmlp: an embedding-based MLP that learns a distributed representation for each of the 16 context positions (256 vocab, 32-dim embeddings), followed by a ReLU hidden layer (128 units) and a 65-class output. Character embeddings capture semantic similarity (e.g., letters vs punctuation) and position-specific patterns, which n-grams and one-hot models miss. Training uses Adam on the full 24k examples with hyperparameters (embedding size, hidden size, learning rate) selected on the last 20% tuning split. If dev accuracy ≤ 0.5157 (label-kn) or inference cost (instructions/item) exceeds label-gbdt (131k), the hypothesis fails.
```

```python
"""label-embmlp: embedding MLP for next-character prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Architecture: 16 positions * 256 vocab * E embeddings -> concat -> ReLU(H) -> 65 logits.
Exported weights: magic 0x454D424C, d=16, E, H, C=65; then float32 arrays in order:
  emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
GRID = [
    {"E": 16, "H": 64, "lr": 3e-3, "epochs": 100, "batch": 64},
    {"E": 32, "H": 128, "lr": 3e-3, "epochs": 100, "batch": 64},
    {"E": 32, "H": 64, "lr": 1e-3, "epochs": 150, "batch": 64},
    {"E": 64, "H": 128, "lr": 1e-3, "epochs": 100, "batch": 64},
]
L2 = 1e-5
SAMPLES = 600000  # max samples per epoch limit (like label-linear)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_eval(X_tr, y_tr, X_va, y_va, cfg, rng):
    d, C = X_tr.shape[1], 65
    E, H = cfg["E"], cfg["H"]
    # init
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n_tr = X_tr.shape[0]
    steps_per_epoch = math.ceil(n_tr / cfg["batch"])
    max_epochs = min(cfg["epochs"], math.ceil(SAMPLES / n_tr))
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, cfg["batch"]):
            idx = order[s:s + cfg["batch"]]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            # embeddings: (batch, d, E)
            emb_x = emb[np.arange(d)[:, None], xb.T].transpose(1, 0, 2)  # (batch, d, E)
            flat = emb_x.reshape(len(xb), -1)  # (batch, d*E)
            h = np.maximum(flat @ W1 + b1, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = (probs / len(yb)).astype(np.float32)  # (batch, C)
            # backprop
            grad_h = grad_out @ W2.T  # (batch, H)
            grad_h[h == 0] = 0  # ReLU gradient
            grad_flat = grad_h @ W1.T  # (batch, d*E)
            # gradients for params
            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(0)
            grad_W1 = flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(0)
            # embedding gradients: need to scatter-add
            grad_emb = np.zeros_like(emb)
            grad_flat_reshaped = grad_flat.reshape(len(xb), d, E)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_flat_reshaped[:, j])
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= cfg["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    emb_x = emb[np.arange(d)[:, None], X_va.T].transpose(1, 0, 2)
    flat = emb_x.reshape(len(X_va), -1)
    h = np.maximum(flat @ W1 + b1, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    acc = (preds == y_va).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # split: last 20% for tuning
    n = len(X)
    tune_size = n // 5
    X_tr, y_tr = X[:-tune_size], y[:-tune_size]
    X_va, y_va = X[-tune_size:], y[-tune_size:]
    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for cfg in GRID:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, cfg, rng)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, cfg, params
    # retrain on full data with best config
    rng = np.random.default_rng(SEED)
    _, best_params = train_eval(X, y, X[:1], y[:1], best_cfg, rng)  # dummy eval, just train
    emb, W1, b1, W2, b2 = best_params
    # pack weights
    magic = 0x454D424C  # 'LBME' little-endian
    out = struct.pack("<5i", magic, d, best_cfg["E"], best_cfg["H"], C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output: 1 byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d, E, H, C
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H], b1[H]
 *   float32 W2[H][C], b2[C]
 * Validates weights size; never reads past buffers. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H + 4L * H
        + 4L * H * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concat embeddings
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int ee = 0; ee < E; ee++) sum += e[ee] * W1[((long)j * E + ee) * H + h];
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // output
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            for (int c = 0; c < C; c++) logits[c] += hv * W2[(long)h * C + c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```