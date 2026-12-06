```hypothesis
We propose "label-embmlp": a neural model that learns a dense embedding for each byte value, concatenates the 16 context embeddings, and passes them through a single ReLU hidden layer to predict the next character. By capturing semantic similarities between characters (e.g., vowels, punctuation) that one-hot linear models ignore, it should generalize better than label-linear/mlp16 while remaining far smaller and faster than label-kn. If dev accuracy does not exceed 0.5157 (label-kn) or inference cost exceeds label-kn's, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning split search
GRID = [(8, 64), (8, 128), (16, 64), (16, 128)]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_FULL = 100
SAMPLES = 600000
TUNE_EPOCHS = 20  # epochs per config during tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, D, H, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    n, d = X.shape
    C = 65
    # Embedding matrix: 256 x D
    emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # W1: (16*D) x H
    W1 = (rng.uniform(-1, 1, (16*D, H)) * math.sqrt(6.0 / (16*D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # Forward
            # Embedding lookup: (batch, 16, D)
            emb_seq = emb[xb]  # (batch, 16, D)
            flat = emb_seq.reshape(batch, 16*D)  # (batch, 16*D)
            h_pre = flat @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # Backprop
            grad_W2 = h.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * (h_pre > 0)
            grad_W1 = flat.T @ grad_h_pre + l2 * W1
            grad_b1 = grad_h_pre.sum(axis=0)
            # Gradient w.r.t. flat embeddings
            grad_flat = grad_h_pre @ W1.T  # (batch, 16*D)
            grad_emb_seq = grad_flat.reshape(batch, 16, D)
            # Accumulate embedding gradients
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.reshape(-1), grad_emb_seq.reshape(-1, D))
            grad_emb += l2 * emb
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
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

def evaluate(X, y, params):
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    emb_seq = emb[X]
    flat = emb_seq.reshape(n, 16*emb.shape[1])
    h = np.maximum(flat @ W1 + b1, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_all.shape[0]
    # Tuning split: last 20% in file order
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_tune, y_tune = X_all[tune_idx], y_all[tune_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_DH = None

    for D, H in GRID:
        cfg_rng = np.random.default_rng(SEED + D*1000 + H)
        params = train_model(X_train, y_train, D, H, TUNE_EPOCHS, cfg_rng)
        acc = evaluate(X_tune, y_tune, params)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_DH = (D, H)

    # Retrain on all data with best config
    D, H = best_DH
    final_rng = np.random.default_rng(SEED + 9999)
    epochs_full = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES / n))
    final_params = train_model(X_all, y_all, D, H, epochs_full, final_rng)

    # Write weights.bin
    emb, W1, b1, W2, b2 = final_params
    magic = 0x454D424D  # "EMBM"
    d = 16
    C = 65
    header = struct.pack("<5i", magic, d, D, H, C)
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
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20
        + 4L * 256 * D
        + 4L * d * D * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_pre = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden pre-activations with bias
        for (int u = 0; u < H; u++) h_pre[u] = b1[u];

        // Accumulate contributions from each context position
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * D;
            const float *W1_block = W1 + (long)j * D * H;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < D; v++) sum += e[v] * W1_block[(long)v * H + u];
                h_pre[u] += sum;
            }
        }

        // ReLU
        for (int u = 0; u < H; u++) h[u] = h_pre[u] > 0.0f ? h_pre[u] : 0.0f;

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```