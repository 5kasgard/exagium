```hypothesis
Family: label-emb (embedding-based linear). Learns a dense embedding for each byte at each of the 16 positions, concatenates them, and applies a linear classifier. This imposes a low-rank structure on the per-position weight matrices, reducing parameters and capturing similarity between byte values. It should beat label-linear if the optimal decision boundaries are low-rank; if full rank is needed, it will underperform.
```

```python
"""label-emb: embedding + linear classifier for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
EMB_DIMS = [4, 8, 16, 32]
LRS = [0.01, 0.03, 0.1]
L2 = 1e-4
BATCH = 64
GRID_EPOCHS = 15
FINAL_EPOCHS = 40
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, E, C, rng):
    # flat_emb: (d*256, E)
    flat_emb = (rng.uniform(-1, 1, (d * 256, E)) * math.sqrt(6.0 / (d * 256))).astype(np.float32)
    W = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b = np.zeros(C, np.float32)
    return flat_emb, W, b

def forward(X, flat_emb, W, b, d, E):
    # X: (n, d) uint8
    n = X.shape[0]
    # indices into flat_emb: (n, d)
    idx = X.astype(np.int32) + np.arange(d, dtype=np.int32) * 256
    # gather embeddings: (n, d, E)
    emb = flat_emb[idx]
    # concatenate: (n, d*E)
    emb_flat = emb.reshape(n, d * E)
    logits = emb_flat @ W + b
    return logits, emb_flat

def loss_and_grad(X, y, flat_emb, W, b, d, E, C, l2):
    n = X.shape[0]
    logits, emb_flat = forward(X, flat_emb, W, b, d, E)
    # stable softmax
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # cross-entropy loss
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    # gradient of loss w.r.t logits
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # gradients
    dW = emb_flat.T @ dlogits + l2 * W
    db = dlogits.sum(axis=0)
    demb_flat = dlogits @ W.T  # (n, d*E)
    demb = demb_flat.reshape(n, d, E)
    # accumulate into flat_emb gradient
    dflat_emb = np.zeros_like(flat_emb)
    for j in range(d):
        idx = X[:, j] + j * 256
        np.add.at(dflat_emb, idx, demb[:, j, :])
    dflat_emb += l2 * flat_emb
    return loss, dflat_emb, dW, db

def train_split(X, y, d, E, C, lr, epochs, rng, l2=L2):
    flat_emb, W, b = init_params(d, E, C, rng)
    # Adam state
    m_emb, v_emb = np.zeros_like(flat_emb), np.zeros_like(flat_emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            _, demb, dW, db = loss_and_grad(Xb, yb, flat_emb, W, b, d, E, C, l2)
            t += 1
            # Adam updates
            for param, grad, m, v in [
                (flat_emb, demb, m_emb, v_emb),
                (W, dW, m_W, v_W),
                (b, db, m_b, v_b)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return flat_emb, W, b

def accuracy(X, y, flat_emb, W, b, d, E):
    logits, _ = forward(X, flat_emb, W, b, d, E)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_idx = slice(0, n - val_size)
    val_idx = slice(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc, best_params = -1, None
    for E in EMB_DIMS:
        for lr in LRS:
            rng_config = np.random.default_rng(SEED)  # same seed for each config
            flat_emb, W, b = train_split(X_train, y_train, d, E, C, lr, GRID_EPOCHS, rng_config)
            acc = accuracy(X_val, y_val, flat_emb, W, b, d, E)
            if acc > best_acc:
                best_acc = acc
                best_params = (E, lr)
    print(f"Tuning: best E={best_params[0]}, lr={best_params[1]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Final training on all data
    E, lr = best_params
    rng_final = np.random.default_rng(SEED)
    flat_emb, W, b = train_split(X, y, d, E, C, lr, FINAL_EPOCHS, rng_final)

    # Write weights.bin
    # Magic: 0x4C424D45 ("LBME" in little-endian)
    magic = 0x4C424D45
    header = struct.pack("<4i", magic, d, E, C)
    out = header
    out += flat_emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || E < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    long emb_sz = (long)d * 256 * E;
    long W_sz = (long)d * E * C;
    long b_sz = C;
    long expected = 16 + 4L * (emb_sz + W_sz + b_sz);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + emb_sz;
    const float *b = W + W_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = (float *)malloc(sizeof(float) * d * E);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding vector
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, sizeof(float) * E);
        }

        // Compute scores = concat * W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int k_idx = 0; k_idx < d * E; k_idx++) {
            float v = concat[k_idx];
            if (v == 0.0f) continue;
            const float *w_row = W + (long)k_idx * C;
            for (int c = 0; c < C; c++) scores[c] += v * w_row[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```