```hypothesis
Family: label-embed. Uses position-specific byte embeddings (E=4) concatenated into a 64-d vector, then a ReLU hidden layer (H=32) and softmax output. Embeddings capture character similarities and positional context better than one-hot linear models, while remaining small and fast. If dev accuracy does not exceed 0.35, the approach fails to beat label-linear.
```

```python
"""label-embed: position-specific byte embeddings + one ReLU layer.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"E": 4, "H": 32, "LR": 1e-3, "L2": 1e-4, "BATCH": 64, "EPOCHS": 50},
    {"E": 4, "H": 64, "LR": 1e-3, "L2": 1e-4, "BATCH": 64, "EPOCHS": 50},
    {"E": 8, "H": 32, "LR": 3e-3, "L2": 1e-4, "BATCH": 64, "EPOCHS": 50},
    {"E": 8, "H": 64, "LR": 3e-3, "L2": 1e-4, "BATCH": 64, "EPOCHS": 50},
]
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def forward(X, params, d, E, H, C):
    """X: (n, d) uint8. Returns logits (n, C)."""
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    # gather embeddings: (n, d, E)
    idx = np.arange(d)[:, None]  # (d, 1)
    embs = emb[idx, X.T]         # (d, n, E)
    embs = embs.transpose(1, 0, 2).reshape(n, d * E)  # (n, d*E)
    # hidden layer
    h = embs @ W1 + b1
    h = np.maximum(h, 0)
    # output
    logits = h @ W2 + b2
    return logits, embs, h

def backward(X, y, embs, h, params, d, E, H, C, L2):
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    # softmax gradient
    logits = h @ W2 + b2
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # gradients for W2, b2
    gW2 = h.T @ probs + L2 * W2
    gb2 = np.sum(probs, axis=0)
    # gradient for hidden layer
    gh = probs @ W2.T
    gh[h <= 0] = 0.0
    # gradients for W1, b1
    gW1 = embs.T @ gh + L2 * W1
    gb1 = np.sum(gh, axis=0)
    # gradients for embeddings
    gemb = np.zeros_like(emb)
    # gh shape (n, H), W1 shape (d*E, H) -> gembs shape (n, d*E)
    gembs = gh @ W1.T  # (n, d*E)
    gembs = gembs.reshape(n, d, E)  # (n, d, E)
    # scatter add into gemb
    for j in range(d):
        np.add.at(gemb[j], X[:, j], gembs[:, j, :])
    gemb += L2 * emb
    return [gemb, gW1, gb1, gW2, gb2]

def train_model(X, y, d, C, hp, rng, epochs, verbose=False):
    E, H = hp["E"], hp["H"]
    LR, L2, BATCH = hp["LR"], hp["L2"], hp["BATCH"]
    n = X.shape[0]
    # initialize parameters
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, embs, h = forward(Xb, params, d, E, H, C)
            grads = backward(Xb, yb, embs, h, params, d, E, H, C, L2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_hp = None

    for hp in GRID:
        params = train_model(X_tr, y_tr, d, C, hp, rng, epochs=hp["EPOCHS"])
        logits, _, _ = forward(X_tune, params, d, hp["E"], hp["H"], C)
        acc = accuracy(logits, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_hp = hp

    # retrain on full data with best hyperparameters
    rng = np.random.default_rng(SEED)
    final_params = train_model(X, y, d, C, best_hp, rng, epochs=best_hp["EPOCHS"] * 2)
    emb, W1, b1, W2, b2 = final_params
    E, H = best_hp["E"], best_hp["H"]

    # write weights.bin
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<5i", magic, d, E, H, C)
    # embeddings: d * 256 * E floats
    emb_bytes = emb.astype("<f4").tobytes()
    # W1: (d*E) * H, b1: H, W2: H * C, b2: C
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256 || E < 1 || H < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // hidden = b1
        memcpy(hidden, b1, H * sizeof(float));
        // add embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            const float *w = W1 + (long)j * E * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int ee = 0; ee < E; ee++) sum += e[ee] * w[(long)ee * H + h];
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // scores = b2
        memcpy(scores, b2, C * sizeof(float));
        // scores += hidden * W2
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```