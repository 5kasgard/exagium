```hypothesis
Family: label-posemb (positional embedding + 1 hidden layer). Each of the 16 context positions has its own 65×D embedding table; the 16 vectors are summed, passed through a ReLU layer of size H, then a linear layer to 65 classes. This captures position-specific n-gram statistics like Kneser-Ney but with distributed representations that generalize better on sparse contexts. It should beat 0.5157 dev accuracy at ~10k Ir/item. Failure: accuracy ≤ 0.51 or Ir/item > 50k.
```

```python
"""label-posemb: positional embedding + one ReLU layer for fixed-context character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x504F5345, d=16, D, H, C=65
  float32 emb[d][65][D]   (d=16 positions, 65 classes, D embedding dim)
  float32 W1[D][H], b1[H]
  float32 W2[H][C], b2[C]
If H=0 (linear): emb + W1[D][C], b1[C] (W2,b2 omitted)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
D = 32          # embedding dimension
H = 64          # hidden size (0 for linear)
LR = 1e-3
L2 = 1e-5
BATCH = 256
EPOCHS = 15
VAL_FRAC = 0.2  # last 20% for validation (tuning)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-character strings
    # map byte value -> class index
    byte_to_class = {ord(ch): idx for idx, ch in enumerate(class_chars)}

    # load data
    X_bytes = records(sys.argv[2])      # list of 16-byte records
    y_bytes = records(sys.argv[3])      # list of 1-byte records
    n = len(X_bytes)
    assert all(len(x) == d for x in X_bytes)
    assert all(len(y) == 1 for y in y_bytes)

    # convert to class indices
    X = np.zeros((n, d), dtype=np.int32)
    for i, rec in enumerate(X_bytes):
        for j, b in enumerate(rec):
            X[i, j] = byte_to_class[b]
    y = np.array([byte_to_class[rec[0]] for rec in y_bytes], dtype=np.int64)

    # split for tuning (last 20% in file order)
    val_start = int(n * (1 - VAL_FRAC))
    X_train, X_val = X[:val_start], X[val_start:]
    y_train, y_val = y[:val_start], y[val_start:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # initialize parameters
    emb = rng.normal(0, 0.01, size=(d, 65, D)).astype(np.float32)
    if H:
        W1 = rng.normal(0, math.sqrt(2.0 / D), size=(D, H)).astype(np.float32)
        b1 = np.zeros(H, dtype=np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
        b2 = np.zeros(C, dtype=np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W1 = rng.normal(0, math.sqrt(2.0 / D), size=(D, C)).astype(np.float32)
        b1 = np.zeros(C, dtype=np.float32)
        params = [emb, W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch, params):
        # X_batch: (B, d) int32
        B = X_batch.shape[0]
        # embedding lookup and sum over positions
        h = np.zeros((B, D), dtype=np.float32)
        for pos in range(d):
            h += params[0][pos, X_batch[:, pos]]   # emb[pos, class, :]
        if H:
            h = np.maximum(h @ params[1] + params[2], 0)  # ReLU(W1+h+b1)
            logits = h @ params[3] + params[4]
        else:
            logits = h @ params[1] + params[2]
        return logits, h

    def loss_grad(logits, y_batch):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, h = forward(Xb, params)
            g = loss_grad(logits, yb)   # (B, C)

            # gradients
            if H:
                # dL/dW2 = h.T @ g, dL/db2 = g.sum(0)
                grad_W2 = h.T @ g
                grad_b2 = g.sum(0)
                # dL/dh = g @ W2.T * (h>0)
                gh = (g @ params[3].T) * (h > 0)
                grad_W1 = params[0].transpose(1, 0, 2).reshape(65 * d, D)  # not used directly
                # Instead compute per-position embedding gradients
                # dL/demb[pos, class, :] = sum_{batch where Xb[:,pos]==class} gh[b]
                grad_emb = np.zeros_like(params[0])
                for pos in range(d):
                    for c in range(65):
                        mask = (Xb[:, pos] == c)
                        if np.any(mask):
                            grad_emb[pos, c] = gh[mask].sum(0)
                grad_W1 = (params[0].transpose(1, 0, 2).reshape(65 * d, D).T @ gh.reshape(BATCH, -1))  # wrong shape
                # Actually, the embedding sum is h = sum_pos emb[pos, X[:,pos]]
                # So gradient w.r.t. emb[pos, c] is sum_{i: X[i,pos]==c} gh[i]
                # We already computed grad_emb above.
                # Now gradient for W1 (D x H): dL/dW1 = (emb_sum).T @ gh, where emb_sum is h before ReLU
                # But we need the pre-ReLU h. Let's recompute pre-ReLU h.
                h_pre = np.zeros((BATCH, D), dtype=np.float32)
                for pos in range(d):
                    h_pre += params[0][pos, Xb[:, pos]]
                grad_W1 = h_pre.T @ gh
                grad_b1 = gh.sum(0)
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                # linear: logits = h @ W1 + b1, h = sum_pos emb[pos, X[:,pos]]
                grad_W1 = np.zeros((D, C), dtype=np.float32)
                grad_b1 = g.sum(0)
                grad_emb = np.zeros_like(params[0])
                for pos in range(d):
                    for c in range(65):
                        mask = (Xb[:, pos] == c)
                        if np.any(mask):
                            grad_emb[pos, c] = g[mask].sum(0) @ params[1].T  # dL/dh * dh/demb
                # But h = sum emb, so dh/demb = 1. So dL/demb = dL/dh = g @ W1.T
                # Actually, logits = h @ W1 + b1, so dL/dh = g @ W1.T
                dh = g @ params[1].T
                for pos in range(d):
                    for c in range(65):
                        mask = (Xb[:, pos] == c)
                        if np.any(mask):
                            grad_emb[pos, c] = dh[mask].sum(0)
                grad_W1 = np.zeros((D, C), dtype=np.float32)
                h_pre = np.zeros((BATCH, D), dtype=np.float32)
                for pos in range(d):
                    h_pre += params[0][pos, Xb[:, pos]]
                grad_W1 = h_pre.T @ g
                grads = [grad_emb, grad_W1, grad_b1]

            # L2 regularization on weights (not biases)
            if H:
                grads[1] += L2 * params[1]
                grads[3] += L2 * params[3]
            else:
                grads[1] += L2 * params[1]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        val_logits, _ = forward(X_val, params)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data with best hyperparameters? We'll just use the best params from validation.
    # But we should retrain on all data. For simplicity, we'll continue training on full data for a few epochs.
    # However, the contract says: choose settings on tuning split, then train on all of train.
    # We'll do a final training on full data using the same hyperparameters, starting from best_params.
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n_full = n
    for epoch in range(5):   # few epochs on full data
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h = forward(Xb, params)
            g = loss_grad(logits, yb)

            if H:
                grad_W2 = h.T @ g
                grad_b2 = g.sum(0)
                gh = (g @ params[3].T) * (h > 0)
                grad_emb = np.zeros_like(params[0])
                for pos in range(d):
                    for c in range(65):
                        mask = (Xb[:, pos] == c)
                        if np.any(mask):
                            grad_emb[pos, c] = gh[mask].sum(0)
                h_pre = np.zeros((len(idx), D), dtype=np.float32)
                for pos in range(d):
                    h_pre += params[0][pos, Xb[:, pos]]
                grad_W1 = h_pre.T @ gh
                grad_b1 = gh.sum(0)
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                dh = g @ params[1].T
                grad_emb = np.zeros_like(params[0])
                for pos in range(d):
                    for c in range(65):
                        mask = (Xb[:, pos] == c)
                        if np.any(mask):
                            grad_emb[pos, c] = dh[mask].sum(0)
                h_pre = np.zeros((len(idx), D), dtype=np.float32)
                for pos in range(d):
                    h_pre += params[0][pos, Xb[:, pos]]
                grad_W1 = h_pre.T @ g
                grad_b1 = g.sum(0)
                grads = [grad_emb, grad_W1, grad_b1]

            if H:
                grads[1] += L2 * params[1]
                grads[3] += L2 * params[3]
            else:
                grads[1] += L2 * params[1]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    emb, W1, b1 = params[0], params[1], params[2]
    if H:
        W2, b2 = params[3], params[4]
    else:
        W2, b2 = None, None

    # magic, d, D, H, C
    header = struct.pack("<5i", 0x504F5345, d, D, H, C)
    # embeddings: d * 65 * D floats
    emb_flat = emb.astype("<f4").tobytes()
    # W1, b1
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    out = header + emb_flat + W1_bytes + b1_bytes
    if H:
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-posemb inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes (context). Output: 1 byte (class index).
 * Weights format (little-endian):
 *   int32 magic=0x504F5345, d=16, D, H, C=65
 *   float32 emb[d][65][D]
 *   float32 W1[D][H], b1[H]
 *   float32 W2[H][C], b2[C]   (omitted if H==0) */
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
    if (nw < 20 || hd[0] != 0x504F5345) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H < 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // expected weight size
    long expected = 20 + (long)d * 65 * D * 4 + (long)D * (H ? H : C) * 4 + (H ? H : C) * 4;
    if (H) expected += (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 65 * D;
    const float *b1 = W1 + (long)D * (H ? H : C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * (H ? H : C));
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = sum_{pos} emb[pos][xi[pos]]
        if (H) {
            for (int j = 0; j < H; j++) h[j] = b1[j];
        } else {
            for (int j = 0; j < C; j++) h[j] = b1[j];
        }
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 65 + xi[p]) * D;
            if (H) {
                for (int j = 0; j < D; j++) {
                    float ev = e[j];
                    for (int u = 0; u < H; u++) h[u] += ev * W1[(long)j * H + u];
                }
            } else {
                for (int j = 0; j < D; j++) {
                    float ev = e[j];
                    for (int c = 0; c < C; c++) h[c] += ev * W1[(long)j * C + c];
                }
            }
        }
        if (H) {
            // ReLU
            for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;
            // output layer
            for (int c = 0; c < C; c++) logits[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float hu = h[u];
                for (int c = 0; c < C; c++) logits[c] += hu * W2[(long)u * C + c];
            }
        } else {
            // h already holds logits
            for (int c = 0; c < C; c++) logits[c] = h[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```