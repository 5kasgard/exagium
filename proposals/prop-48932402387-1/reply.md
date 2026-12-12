```hypothesis
Family: label-embmlp (positional embeddings + 2-layer MLP). Character prediction benefits from learned embeddings of each context byte and nonlinear interactions. A small 2-hidden-layer MLP (128, 64) on top of 32-dim positional embeddings should capture n-gram statistics better than linear models while staying far cheaper than Kneser-Ney at inference. If dev accuracy is not >0.5157 or inference cost exceeds label-gbdt, the hypothesis fails.
```

```python
"""label-embmlp: positional embeddings + 2-hidden-layer MLP for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: 16 positions x 256 vocab -> 32-dim embeddings -> concat (512) -> FC128 ReLU -> FC64 ReLU -> FC65 linear.
Adam lr=1e-3, L2=1e-5, batch=256, epochs up to 50 with early stopping on last 20% tuning split.
Weights format (little-endian):
  int32 magic=0x454D424C, d=16, E=32, num_hidden=2, C=65
  int32 hidden_sizes[2] = {128, 64}
  float32 embeddings[d][256][E]
  float32 W1[512][128], b1[128]
  float32 W2[128][64], b2[64]
  float32 W3[64][65], b3[65]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5
E = 32
HIDDEN_SIZES = [128, 64]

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: last 20% for tuning (validation)
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]
    n_train = train_X.shape[0]

    rng = np.random.default_rng(SEED)

    # initialize parameters
    # embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # layer 1: input dim = d*E = 512
    in_dim = d * E
    W1 = rng.uniform(-1, 1, (in_dim, HIDDEN_SIZES[0])).astype(np.float32) * math.sqrt(6.0 / in_dim)
    b1 = np.zeros(HIDDEN_SIZES[0], np.float32)
    # layer 2
    W2 = rng.uniform(-1, 1, (HIDDEN_SIZES[0], HIDDEN_SIZES[1])).astype(np.float32) * math.sqrt(6.0 / HIDDEN_SIZES[0])
    b2 = np.zeros(HIDDEN_SIZES[1], np.float32)
    # output layer
    W3 = rng.uniform(-1, 1, (HIDDEN_SIZES[1], C)).astype(np.float32) * math.sqrt(6.0 / HIDDEN_SIZES[1])
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch, emb, W1, b1, W2, b2, W3, b3):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # embedding lookup
        emb_concat = np.zeros((B, d * E), np.float32)
        for j in range(d):
            emb_concat[:, j*E:(j+1)*E] = emb[j, X_batch[:, j]]
        h1 = emb_concat @ W1 + b1
        h1 = np.maximum(h1, 0)  # ReLU
        h2 = h1 @ W2 + b2
        h2 = np.maximum(h2, 0)  # ReLU
        logits = h2 @ W3 + b3
        return logits, emb_concat, h1, h2

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, emb_concat, h1, h2 = forward(X_batch, emb, W1, b1, W2, b2, W3, b3)
        # softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # L2 regularization
        loss += 0.5 * L2 * (np.sum(emb*emb) + np.sum(W1*W1) + np.sum(W2*W2) + np.sum(W3*W3))

        # gradients
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        dW3 = h2.T @ dlogits + L2 * W3
        db3 = dlogits.sum(axis=0)

        dh2 = dlogits @ W3.T
        dh2[h2 <= 0] = 0.0  # ReLU grad
        dW2 = h1.T @ dh2 + L2 * W2
        db2 = dh2.sum(axis=0)

        dh1 = dh2 @ W2.T
        dh1[h1 <= 0] = 0.0  # ReLU grad
        dW1 = emb_concat.T @ dh1 + L2 * W1
        db1 = dh1.sum(axis=0)

        # embedding gradients
        demb = np.zeros_like(emb)
        for j in range(d):
            # accumulate gradients for each position
            idx = X_batch[:, j]
            grad_j = dh1[:, j*E:(j+1)*E]
            np.add.at(demb[j], idx, grad_j)
        demb += L2 * emb

        grads = [demb, dW1, db1, dW2, db2, dW3, db3]
        return loss, grads

    def evaluate(X_eval, y_eval):
        B = X_eval.shape[0]
        correct = 0
        for s in range(0, B, BATCH):
            xb = X_eval[s:s+BATCH]
            yb = y_eval[s:s+BATCH]
            logits, _, _, _ = forward(xb, emb, W1, b1, W2, b2, W3, b3)
            pred = logits.argmax(axis=1)
            correct += (pred == yb).sum()
        return correct / B

    # training loop on train split with validation for early stopping
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb = train_X[idx]
            yb = train_y[idx]
            loss, grads = loss_and_grad(xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        val_acc = evaluate(val_X, val_y)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on full dataset for best_epoch+1 epochs (or just use best_params and continue? We'll retrain from scratch for determinism)
    # Re-initialize with same seed and train on full data for best_epoch+1 epochs.
    rng = np.random.default_rng(SEED)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    W1 = rng.uniform(-1, 1, (in_dim, HIDDEN_SIZES[0])).astype(np.float32) * math.sqrt(6.0 / in_dim)
    b1 = np.zeros(HIDDEN_SIZES[0], np.float32)
    W2 = rng.uniform(-1, 1, (HIDDEN_SIZES[0], HIDDEN_SIZES[1])).astype(np.float32) * math.sqrt(6.0 / HIDDEN_SIZES[0])
    b2 = np.zeros(HIDDEN_SIZES[1], np.float32)
    W3 = rng.uniform(-1, 1, (HIDDEN_SIZES[1], C)).astype(np.float32) * math.sqrt(6.0 / HIDDEN_SIZES[1])
    b3 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            loss, grads = loss_and_grad(xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # final parameters
    emb, W1, b1, W2, b2, W3, b3 = params

    # write weights.bin
    magic = 0x454D424C  # "LBME"
    hidden_sizes_arr = np.array(HIDDEN_SIZES, dtype=np.int32)
    header = struct.pack("<5i", magic, d, E, len(HIDDEN_SIZES), C)
    header += hidden_sizes_arr.tobytes()
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d=16, E=32, num_hidden=2, C=65
 *   int32 hidden_sizes[2] = {128, 64}
 *   float32 embeddings[d][256][E]
 *   float32 W1[d*E][128], b1[128]
 *   float32 W2[128][64], b2[64]
 *   float32 W3[64][65], b3[65]
 */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], num_hidden = hdr[3], C = hdr[4];
    if (d != 16 || E != 32 || num_hidden != 2 || C != 65) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    int32_t *hidden_sizes = (int32_t *)(hdr + 5);
    int H1 = hidden_sizes[0], H2 = hidden_sizes[1];
    if (H1 != 128 || H2 != 64) { fprintf(stderr, "unexpected hidden sizes\n"); return 3; }

    // pointer arithmetic
    float *p = (float *)(hidden_sizes + num_hidden);
    float *emb = p; p += d * 256 * E;
    float *W1 = p; p += d * E * H1;
    float *b1 = p; p += H1;
    float *W2 = p; p += H1 * H2;
    float *b2 = p; p += H2;
    float *W3 = p; p += H2 * C;
    float *b3 = p; p += C;

    // validate total size
    long expected = (long)(hdr + 5) * 4 + num_hidden * 4
                  + (long)d * 256 * E * 4
                  + (long)d * E * H1 * 4 + H1 * 4
                  + (long)H1 * H2 * 4 + H2 * 4
                  + (long)H2 * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(d * E * sizeof(float));
    float *h1 = malloc(H1 * sizeof(float));
    float *h2 = malloc(H2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }

        // layer 1: emb_concat (512) -> h1 (128)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += emb_concat[v] * W1[v * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f; // ReLU
        }

        // layer 2: h1 (128) -> h2 (64)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[v * H2 + u];
            h2[u] = sum > 0.0f ? sum : 0.0f; // ReLU
        }

        // output layer: h2 (64) -> logits (65)
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[v * C + c];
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