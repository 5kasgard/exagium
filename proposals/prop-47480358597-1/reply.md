```hypothesis
Family: position-aware character embedding MLP (emb-mlp). It learns distributed representations for each of the 256 byte values and 16 positions, combines them, and passes through one ReLU hidden layer to predict the next character. This should beat Kneser-Ney by generalizing across similar byte contexts (e.g., vowels, punctuation) which discrete n-grams cannot. Failure to exceed 0.5157 would indicate that for 16-byte context, explicit smoothing of observed n-grams remains superior to shallow neural generalization.
```

```python
"""Position-aware embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Grid-searches hyperparams on last 20% of train.in, then trains on all data.
Exports: magic 0x454D424D, d, E, H, C, V=256; float32 arrays:
byte_emb[V][E], pos_emb[d][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
GRID_EPOCHS = 30
FULL_EPOCHS = 100
BATCH = 64
L2 = 1e-4
LR_GRID = [1e-3, 3e-3]
E_GRID = [8, 16]
H_GRID = [32, 64]
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(V, d, E, H, C, rng):
    scale_emb = 1.0 / math.sqrt(E)
    byte_emb = rng.normal(0, scale_emb, (V, E)).astype(np.float32)
    pos_emb = rng.normal(0, scale_emb, (d, E)).astype(np.float32)
    fan_in = d * E
    scale_w1 = math.sqrt(2.0 / fan_in)
    W1 = rng.normal(0, scale_w1, (fan_in, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    scale_w2 = 1.0 / math.sqrt(H)
    W2 = rng.normal(0, scale_w2, (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return byte_emb, pos_emb, W1, b1, W2, b2

def forward(X, byte_emb, pos_emb, W1, b1, W2, b2):
    N, d = X.shape
    E = byte_emb.shape[1]
    H = W1.shape[1]
    x = np.empty((N, d * E), np.float32)
    for j in range(d):
        x[:, j*E:(j+1)*E] = byte_emb[X[:, j]] + pos_emb[j]
    h = x @ W1 + b1
    np.maximum(h, 0, out=h)
    logits = h @ W2 + b2
    return x, h, logits

def loss_and_grad(X, y, byte_emb, pos_emb, W1, b1, W2, b2):
    N, d = X.shape
    E = byte_emb.shape[1]
    H = W1.shape[1]
    C = W2.shape[1]
    x, h, logits = forward(X, byte_emb, pos_emb, W1, b1, W2, b2)
    max_logit = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logit)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    dW2 = h.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ W2.T
    dh[h == 0] = 0.0
    dW1 = x.T @ dh + L2 * W1
    db1 = dh.sum(axis=0)
    dx = dh @ W1.T
    dbyte_emb = np.zeros_like(byte_emb)
    dpos_emb = np.zeros_like(pos_emb)
    for j in range(d):
        dbyte_emb[X[:, j]] += dx[:, j*E:(j+1)*E]
        dpos_emb[j] += dx[:, j*E:(j+1)*E].sum(axis=0)
    return loss, (dbyte_emb, dpos_emb, dW1, db1, dW2, db2)

def adam_update(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(X, y, byte_emb, pos_emb, W1, b1, W2, b2):
    _, _, logits = forward(X, byte_emb, pos_emb, W1, b1, W2, b2)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_loop(X, y, X_val, y_val, config, epochs, rng):
    V, d, C = 256, X.shape[1], config['C']
    E, H, lr = config['E'], config['H'], config['lr']
    byte_emb, pos_emb, W1, b1, W2, b2 = init_params(V, d, E, H, C, rng)
    params = [byte_emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    best_val = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            t += 1
            loss, grads = loss_and_grad(X[idx], y[idx], byte_emb, pos_emb, W1, b1, W2, b2)
            adam_update(params, grads, state, t, lr)
        if X_val is not None:
            val_acc = accuracy(X_val, y_val, byte_emb, pos_emb, W1, b1, W2, b2)
            if val_acc > best_val:
                best_val = val_acc
                best_params = [p.copy() for p in params]
    if best_params is not None:
        return best_params, best_val
    return params, accuracy(X_val, y_val, byte_emb, pos_emb, W1, b1, W2, b2) if X_val is not None else 0.0

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    V = 256
    N = X.shape[0]
    split = int(N * (1 - VAL_FRACTION))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_config = None
    best_val_acc = -1.0
    best_params = None

    for E in E_GRID:
        for H in H_GRID:
            for lr in LR_GRID:
                config = {'E': E, 'H': H, 'lr': lr, 'C': C}
                params, val_acc = train_loop(X_train, y_train, X_val, y_val, config, GRID_EPOCHS, rng)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_config = config
                    best_params = params
    print(f"Best config: {best_config}, val_acc={best_val_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    full_rng = np.random.default_rng(SEED)
    final_params, _ = train_loop(X, y, None, None, best_config, FULL_EPOCHS, full_rng)
    byte_emb, pos_emb, W1, b1, W2, b2 = final_params

    E, H = best_config['E'], best_config['H']
    magic = 0x454D424D
    out = struct.pack("<6i", magic, d, E, H, C, V)
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Position-aware embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index 0..C-1).
 * Weights format: magic 0x454D424D, int32 d, E, H, C, V=256;
 * float32 byte_emb[V][E], pos_emb[d][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4], V = hd[5];
    if (d != 16 || V != 256 || C != 65 || E <= 0 || H <= 0 ||
        nw != 24 + 4L * ((long)V * E + (long)d * E + (long)d * E * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *byte_emb = (const float *)(hd + 6);
    const float *pos_emb = byte_emb + (long)V * E;
    const float *W1 = pos_emb + (long)d * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + (long)xi[j] * E;
            const float *pe = pos_emb + (long)j * E;
            float *xe = x_emb + j * E;
            for (int e = 0; e < E; e++) xe[e] = be[e] + pe[e];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + h;
            for (int e = 0; e < d * E; e++, w += H) sum += x_emb[e] * w[0];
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
    return 0;
}
```