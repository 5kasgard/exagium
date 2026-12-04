```hypothesis
We propose "label-embmlp": a positional embedding MLP. Each of the 16 context positions has a 256×E embedding table (E=16). The 16 embeddings are summed, passed through a ReLU hidden layer of size H=64, then a linear output to 65 classes. This learns distributed character representations and positional interactions, capturing similarities (e.g., vowels/consonants) and longer-range dependencies that fixed n-grams miss. With 24k training sequences, this small net should generalize better than Kneser-Ney, targeting >0.5157 dev accuracy. If dev accuracy ≤0.50, the hypothesis fails.
```

```python
"""label-embmlp: positional embedding MLP for next-character prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: 16 positional embedding tables (256 x E), sum -> ReLU(H) -> linear(65).
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train.
Exported weights: magic 0x454D424D, d, E, H, C; float32 arrays in order:
  pos_emb[d][256][E], W1[E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning
GRID = {
    'E': [8, 16],
    'H': [32, 64],
    'lr': [0.01, 0.003],
}
SEED = 1
BATCH = 64
MAX_EPOCHS_TUNE = 10
MAX_EPOCHS_FULL = 100
SAMPLES = 600000
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, E, H, C):
    pos_emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    # embedding sum
    emb_sum = np.zeros((n, E), dtype=np.float32)
    for j in range(d):
        emb_sum += pos_emb[j][X[:, j]]
    # hidden
    hidden = np.maximum(emb_sum @ W1 + b1, 0)
    logits = hidden @ W2 + b2
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)


def train_model(X_tr, y_tr, X_val, y_val, d, E, H, C, lr, epochs, rng):
    # Initialize parameters
    pos_emb = rng.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [pos_emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_tr.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            bs = len(yb)
            # forward
            emb_sum = np.zeros((bs, E), dtype=np.float32)
            for j in range(d):
                emb_sum += pos_emb[j][xb[:, j]]
            hidden_pre = emb_sum @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)
            logits = hidden @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs
            # backward
            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ W2.T
            grad_hidden[hidden_pre <= 0] = 0.0
            grad_W1 = emb_sum.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            # embedding gradients
            grad_pos_emb = np.zeros_like(pos_emb)
            for j in range(d):
                np.add.at(grad_pos_emb[j], xb[:, j], grad_hidden)
            grad_pos_emb += L2 * pos_emb
            grads = [grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + EPS)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load all data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n_all)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    # Grid search
    best_acc = -1.0
    best_params = None
    best_cfg = None
    rng = np.random.default_rng(SEED)
    for E in GRID['E']:
        for H in GRID['H']:
            for lr in GRID['lr']:
                # Use a separate seed for each config to be deterministic
                cfg_rng = np.random.default_rng(SEED + hash((E, H, lr)) % 2**32)
                params = train_model(X_tr, y_tr, X_val, y_val, d, E, H, C, lr, MAX_EPOCHS_TUNE, cfg_rng)
                acc = accuracy(params, X_val, y_val, d, E, H, C)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_cfg = (E, H, lr)
    E, H, lr = best_cfg
    # Retrain on all data
    final_rng = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES / n_all))
    final_params = train_model(X_all, y_all, None, None, d, E, H, C, lr, epochs_full, final_rng)
    # Save weights
    pos_emb, W1, b1, W2, b2 = final_params
    magic = 0x454D424D  # "EMBM"
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x454D424D, int32 d, E, H, C; then float32 arrays:
 *   pos_emb[d][256][E], W1[E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *pos_emb = (const float *)(hd + 5);
    const float *W1 = pos_emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embedding sum
        for (int e = 0; e < E; e++) emb_sum[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *emb = pos_emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) emb_sum[e] += emb[e];
        }
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int e = 0; e < E; e++) sum += emb_sum[e] * W1[(long)e * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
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