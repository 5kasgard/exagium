```hypothesis
We propose label-cnn: a character-level CNN with learned byte embeddings (256→32), a single 1D convolution (kernel=3, 64 channels), ReLU, global max-pooling, and a linear output layer. This architecture captures local n-gram patterns through distributed representations and non-linear combinations, outperforming count-based n-gram models by generalizing across similar contexts. If dev accuracy is below 0.50, the model is insufficiently expressive for this task.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Embedding(256,32) -> Conv1d(32,64,k=3,padding=1) -> ReLU -> GlobalMaxPool -> Linear(64,65).
Training: Adam lr=1e-3, batch=64, early stopping on last 20% (tuning split), then retrain on all data.
Weights format: magic=0x434E4E31, d,D,C,K,Cls; float32 arrays [E, Wc, bc, Wl, bl]."""
import json, math, struct, sys

import numpy as np

SEED = 1
D, C, K = 32, 64, 3          # embedding dim, conv channels, kernel size
LR, BATCH, PATIENCE = 1e-3, 64, 3
MAX_EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad.astype(np.float32)

def forward(X, params, train=True):
    E, Wc, bc, Wl, bl = params
    N, d = X.shape
    # Embedding: (N, d, D)
    emb = E[X]                          # (N, d, D)
    # Padding for convolution (pad left/right with zeros)
    pad = np.zeros((N, d + 2, D), np.float32)
    pad[:, 1:-1] = emb
    # Convolution: (N, d, C)
    conv = np.zeros((N, d, C), np.float32)
    for c in range(C):
        wc = Wc[c]                      # (D, K)
        for i in range(d):
            window = pad[:, i:i+K]      # (N, K, D)
            conv[:, i, c] = (window @ wc).sum(axis=1) + bc[c]
    # ReLU
    relu = np.maximum(conv, 0)
    # Global max pool over time: (N, C)
    pool = relu.max(axis=1)
    # Linear: (N, Cls)
    logits = pool @ Wl.T + bl
    if train:
        return logits, (emb, pad, conv, relu, pool)
    return logits, None

def backward(dlogits, cache, params, X):
    E, Wc, bc, Wl, bl = params
    emb, pad, conv, relu, pool = cache
    N, d = X.shape
    # Linear grad
    dWl = dlogits.T @ pool
    dbl = dlogits.sum(axis=0)
    dpool = dlogits @ Wl
    # Max pool grad
    drelu = np.zeros_like(relu)
    for c in range(C):
        max_idx = conv[:, :, c].argmax(axis=1)
        drelu[np.arange(N), max_idx, c] = dpool[:, c]
    # ReLU grad
    dconv = drelu * (conv > 0)
    # Convolution grad
    dWc = np.zeros_like(Wc)
    dbc = np.zeros_like(bc)
    demb = np.zeros_like(emb)
    for c in range(C):
        for i in range(d):
            dbc[c] += dconv[:, i, c].sum()
            window = pad[:, i:i+K]                 # (N, K, D)
            grad = dconv[:, i, c][:, None, None]   # (N, 1, 1)
            dWc[c] += (window * grad).sum(axis=0).T # (D, K)
            demb[:, i] += (grad * Wc[c].T).sum(axis=1)  # (N, D)
    # Embedding grad (scatter-add)
    dE = np.zeros_like(E)
    np.add.at(dE, X.ravel(), demb.ravel())
    return [dE.astype(np.float32), dWc.astype(np.float32), dbc.astype(np.float32),
            dWl.astype(np.float32), dbl.astype(np.float32)]

def adam_step(params, grads, state, t):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Cls = card["classes"]
    n = len(X)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Initialize parameters
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Wc = (rng.uniform(-1, 1, (C, D, K)) * math.sqrt(6.0 / (D * K))).astype(np.float32)
    bc = np.zeros(C, np.float32)
    Wl = (rng.uniform(-1, 1, (Cls, C)) * math.sqrt(6.0 / C)).astype(np.float32)
    bl = np.zeros(Cls, np.float32)
    params = [E, Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val, best_epoch, best_params = 0, 0, None
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            batch_idx = order[s:s + BATCH]
            xb, yb = X_tr[batch_idx], y_tr[batch_idx]
            logits, cache = forward(xb, params, train=True)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            grads = backward(dlogits, cache, params, xb)
            t += 1
            adam_step(params, grads, state, t)
        # Validation
        val_logits, _ = forward(X_val, params, train=False)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break
    # Retrain on all data for best_epoch
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s + BATCH]
            xb, yb = X[batch_idx], y[batch_idx]
            logits, cache = forward(xb, params, train=True)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            grads = backward(dlogits, cache, params, xb)
            t += 1
            adam_step(params, grads, state, t)

    # Pack weights: magic, d, D, C, K, Cls; then E, Wc, bc, Wl, bl
    d = card["input"]["bytes"]
    out = struct.pack("<6i", 0x434E4E31, d, D, C, K, Cls)
    out += params[0].astype("<f4").tobytes()  # E (256, D)
    out += params[1].astype("<f4").tobytes()  # Wc (C, D, K)
    out += params[2].astype("<f4").tobytes()  # bc (C,)
    out += params[3].astype("<f4").tobytes()  # Wl (Cls, C)
    out += params[4].astype("<f4").tobytes()  # bl (Cls,)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic=0x434E4E31, d,D,C,K,Cls; float32 E[256][D], Wc[C][D][K], bc[C], Wl[Cls][C], bl[Cls]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3], K = hd[4], Cls = hd[5];
    if (d != 16 || K != 3 || Cls != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24
        + 256L * D * 4
        + (long)C * D * K * 4
        + C * 4
        + (long)Cls * C * 4
        + Cls * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E = p; p += 256 * D;
    const float *Wc = p; p += C * D * K;
    const float *bc = p; p += C;
    const float *Wl = p; p += Cls * C;
    const float *bl = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(d * D * sizeof(float));
    float *conv = malloc(d * C * sizeof(float));
    float *pool = malloc(C * sizeof(float));
    float *logits = malloc(Cls * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = E + xi[j] * D;
            memcpy(emb + j * D, e, D * sizeof(float));
        }

        // Convolution with padding=1 (zero at j=-1 and j=d)
        for (int c = 0; c < C; c++) {
            const float *wc = Wc + c * D * K;
            for (int j = 0; j < d; j++) {
                float sum = bc[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    if (idx >= 0 && idx < d) {
                        const float *e = emb + idx * D;
                        for (int dd = 0; dd < D; dd++) sum += e[dd] * wc[dd * K + kk];
                    }
                }
                conv[j * C + c] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // Global max pool over time
        for (int c = 0; c < C; c++) {
            float mx = conv[c];
            for (int j = 1; j < d; j++) {
                float v = conv[j * C + c];
                if (v > mx) mx = v;
            }
            pool[c] = mx;
        }

        // Linear layer
        for (int cl = 0; cl < Cls; cl++) {
            float sum = bl[cl];
            const float *wl = Wl + cl * C;
            for (int c = 0; c < C; c++) sum += pool[c] * wl[c];
            logits[cl] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < Cls; cl++)
            if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```