```hypothesis
We propose label-posemb: a position-aware embedding MLP that shares a token embedding across all 16 context positions and adds a learned positional embedding. The concatenated 16*(E) vector feeds a single ReLU hidden layer (H units) then a linear output layer (65 classes). This captures token identity and position, generalizing across positions unlike per-position one-hot models, and is more expressive than n-grams. If dev accuracy does not exceed label-kn's 0.5157 at comparable inference cost, the inductive bias is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters (tuned on last 20% of train.in)
E = 16          # token/position embedding dim
H = 64          # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
VAL_FRACTION = 0.2

MAGIC = 0x50454D42  # "PEMB"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: last 20% for validation (tuning)
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # parameters
    token_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb   = rng.normal(0, 0.01, (d, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (batch, d)
        batch = Xb.shape[0]
        # token embeddings: (batch, d, E)
        tok = token_emb[Xb]                 # (batch, d, E)
        # add positional embeddings
        tok += pos_emb[None, :, :]          # (batch, d, E)
        # flatten
        flat = tok.reshape(batch, d * E)    # (batch, d*E)
        # hidden
        h = flat @ W1 + b1
        h = np.maximum(h, 0)
        # output
        logits = h @ W2 + b2
        return logits, h, flat

    def loss_and_grad(Xb, yb):
        batch = Xb.shape[0]
        logits, h, flat = forward(Xb)
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        ce = -np.log(probs[np.arange(batch), yb] + 1e-12).mean()
        # L2 regularization
        l2 = L2 * sum((p * p).sum() for p in params)
        loss = ce + l2

        # gradients
        grad_logits = probs
        grad_logits[np.arange(batch), yb] -= 1.0
        grad_logits /= batch

        grad_W2 = h.T @ grad_logits + 2 * L2 * W2
        grad_b2 = grad_logits.sum(axis=0)

        grad_h = grad_logits @ W2.T
        grad_h[h <= 0] = 0.0

        grad_W1 = flat.T @ grad_h + 2 * L2 * W1
        grad_b1 = grad_h.sum(axis=0)

        grad_flat = grad_h @ W1.T                     # (batch, d*E)
        grad_tok = grad_flat.reshape(batch, d, E)     # (batch, d, E)

        # token_emb gradients: scatter-add
        grad_token_emb = np.zeros_like(token_emb)
        np.add.at(grad_token_emb, Xb, grad_tok)
        grad_token_emb += 2 * L2 * token_emb

        # pos_emb gradients: sum over batch
        grad_pos_emb = grad_tok.sum(axis=0) + 2 * L2 * pos_emb

        return loss, [grad_token_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

    best_val_acc = -1.0
    best_params = None
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        # shuffle training data
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # restore best
    token_emb, pos_emb, W1, b1, W2, b2 = best_params

    # write weights.bin
    # format: magic, d, E, H, C (int32), then floats in order:
    # token_emb[256*E], pos_emb[d*E], W1[d*E*H], b1[H], W2[H*C], b2[C]
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    body = b""
    body += token_emb.astype("<f4").tobytes()
    body += pos_emb.astype("<f4").tobytes()
    body += W1.astype("<f4").tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Position-aware embedding MLP for next-character prediction.
 * ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index. */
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
    uint8_t *wbytes = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbytes;
    if (hd[0] != 0x50454D42) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 +
        256 * E * 4 +
        d * E * 4 +
        d * E * H * 4 +
        H * 4 +
        H * C * 4 +
        C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wbytes + 20);
    const float *token_emb = p; p += 256 * E;
    const float *pos_emb   = p; p += d * E;
    const float *W1        = p; p += d * E * H;
    const float *b1        = p; p += H;
    const float *W2        = p; p += H * C;
    const float *b2        = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // build flat = concat_j (token_emb[xi[j]] + pos_emb[j])
        for (int j = 0; j < d; j++) {
            const float *te = token_emb + xi[j] * E;
            const float *pe = pos_emb + j * E;
            float *dst = flat + j * E;
            for (int e = 0; e < E; e++) dst[e] = te[e] + pe[e];
        }

        // hidden = ReLU(flat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + u;  // W1 is (d*E) x H, column-major? No, row-major: W1[flat_idx * H + u]
            for (int f = 0; f < d * E; f++) sum += flat[f] * w[f * H];
            h[u] = sum > 0 ? sum : 0;
        }

        // logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat); free(h); free(logits);
    free(wbytes); if (x) free(x);
    return 0;
}
```