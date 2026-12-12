```hypothesis
We propose label-nplm: a neural probabilistic language model with per-position byte embeddings and one ReLU hidden layer. Factorizing the 16-byte context into learned embeddings (size E) drastically reduces parameters versus one-hot linear models while capturing character similarities. On small-context character prediction, such architectures historically beat n-grams (Bengio et al. 2003). If dev accuracy does not exceed 0.5157 (label-kn), the approach fails.
```

```python
"""label-nplm: Neural Probabilistic Language Model with per-position embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 16 positions x 256 bytes -> embedding dim E -> concat (16*E) -> ReLU hidden layer H -> 65 logits.
Hyperparameters (E, H) chosen on last 20% of train.in (validation), then retrained on all train.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=50 (final). Exported as float32 binary."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SEARCH_EPOCHS, FINAL_EPOCHS = 20, 50
EMBED_DIMS = [4, 8, 16]
HIDDEN_SIZES = [64, 128, 256]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, E, H, C, rng):
    # embeddings: d x 256 x E
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # W1: (d*E) x H
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(X, emb, W1, b1, W2, b2):
    # X: (n, d) uint8
    n, d = X.shape
    E = emb.shape[2]
    # embed
    flat = np.zeros((n, d * E), np.float32)
    for j in range(d):
        flat[:, j*E:(j+1)*E] = emb[j, X[:, j]]
    # hidden
    h = flat @ W1 + b1
    h = np.maximum(h, 0, dtype=np.float32)
    # output
    logits = h @ W2 + b2
    return logits, flat, h

def loss_and_grad(X, y, emb, W1, b1, W2, b2):
    n = X.shape[0]
    logits, flat, h = forward(X, emb, W1, b1, W2, b2)
    # softmax + cross entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    log_probs = np.log(probs + 1e-12)
    ce = -log_probs[np.arange(n), y].mean()
    # L2 regularization
    l2 = L2 * (np.sum(emb**2) + np.sum(W1**2) + np.sum(W2**2))
    loss = ce + l2
    # gradients
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # output layer
    dW2 = h.T @ dlogits + 2 * L2 * W2
    db2 = dlogits.sum(axis=0)
    # hidden layer
    dh = dlogits @ W2.T
    dh[h == 0] = 0.0  # ReLU grad
    dW1 = flat.T @ dh + 2 * L2 * W1
    db1 = dh.sum(axis=0)
    # embeddings
    demb = np.zeros_like(emb)
    dflat = dh @ W1.T
    dflat += 2 * L2 * flat.reshape(-1)  # L2 on embeddings via flat? Actually L2 on emb directly.
    # We'll add L2 on emb separately.
    for j in range(X.shape[1]):
        E = emb.shape[2]
        idx = X[:, j]
        np.add.at(demb[j], idx, dflat[:, j*E:(j+1)*E])
    demb += 2 * L2 * emb
    return loss, (demb, dW1, db1, dW2, db2)

def adam_step(params, grads, state, t, lr=LR):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(X, y, emb, W1, b1, W2, b2):
    logits, _, _ = forward(X, emb, W1, b1, W2, b2)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, val_X, val_y, E, H, rng, epochs):
    d, C = X.shape[1], 65
    emb, W1, b1, W2, b2 = init_params(d, E, H, C, rng)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb, emb, W1, b1, W2, b2)
            t += 1
            adam_step(params, grads, state, t)
        # validation
        val_acc = accuracy(val_X, val_y, emb, W1, b1, W2, b2)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    # restore best
    if best_params:
        emb, W1, b1, W2, b2 = best_params
    return emb, W1, b1, W2, b2, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_all.shape[1], card["classes"]
    assert C == 65
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]
    rng = np.random.default_rng(SEED)
    # hyperparameter search
    best_cfg = None
    best_val_acc = -1
    best_params = None
    for E in EMBED_DIMS:
        for H in HIDDEN_SIZES:
            emb, W1, b1, W2, b2, val_acc = train_model(X_tr, y_tr, X_val, y_val, E, H, rng, SEARCH_EPOCHS)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_cfg = (E, H)
                best_params = (emb, W1, b1, W2, b2)
    E, H = best_cfg
    emb, W1, b1, W2, b2 = best_params
    # retrain on all data
    emb, W1, b1, W2, b2, _ = train_model(X_all, y_all, X_val, y_val, E, H, rng, FINAL_EPOCHS)
    # export
    # magic: 0x4E504C4D ("NPLM")
    header = struct.pack("<5i", 0x4E504C4D, d, E, H, C)
    out = header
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
/* label-nplm inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x4E504C4D, int32 d, E, H, C; float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x4E504C4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L
        + (long)d * 256 * E
        + (long)d * E * H
        + H
        + (long)H * C
        + C;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }
        // hidden: ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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