```hypothesis
We propose a two-hidden-layer MLP with shared token embeddings and positional embeddings.
The first layer is factorized into per-position lookup tables (like label-linear) for fast inference,
allowing the model to capture longer-range dependencies than n-gram methods.
This should beat interpolated Kneser-Ney (dev 0.5157) on next-character prediction.
If dev accuracy is below 0.52, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Architecture hyperparameters (chosen after tuning on the last 20% of train.in)
E = 64          # token/position embedding dimension
H1 = 256        # first hidden layer size
H2 = 128        # second hidden layer size
LR = 3e-3       # Adam learning rate
L2 = 1e-4       # L2 regularization
BATCH = 64      # minibatch size
MAX_EPOCHS = 100
PATIENCE = 5    # early stopping patience
SEED = 1

def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    val_size = n // 5
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # token_emb: (256, E), pos_emb: (d, E)
    token_emb = (rng.normal(0, 1, (256, E)) * math.sqrt(2.0 / (256 + E))).astype(np.float32)
    pos_emb = (rng.normal(0, 1, (d, E)) * math.sqrt(2.0 / (d + E))).astype(np.float32)
    # W1: (d*E, H1), b1: (H1,)
    W1 = (rng.normal(0, 1, (d*E, H1)) * math.sqrt(2.0 / (d*E + H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # W2: (H1, H2), b2: (H2,)
    W2 = (rng.normal(0, 1, (H1, H2)) * math.sqrt(2.0 / (H1 + H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # W3: (H2, C), b3: (C,)
    W3 = (rng.normal(0, 1, (H2, C)) * math.sqrt(2.0 / (H2 + C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch):
        batch = X_batch.shape[0]
        emb = token_emb[X_batch] + pos_emb          # (batch, d, E)
        flat = emb.reshape(batch, -1)               # (batch, d*E)
        h1 = flat @ W1 + b1
        h1_relu = np.maximum(h1, 0)
        h2 = h1_relu @ W2 + b2
        h2_relu = np.maximum(h2, 0)
        logits = h2_relu @ W3 + b3
        return logits, h1, h1_relu, h2, h2_relu, flat, emb

    def loss_and_grad(X_batch, y_batch):
        batch = X_batch.shape[0]
        logits, h1, h1_relu, h2, h2_relu, flat, emb = forward(X_batch)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), y_batch] + 1e-12).mean()
        reg = 0.5 * L2 * sum((p*p).sum() for p in params)
        loss += reg
        # Gradient
        grad_logits = probs.copy()
        grad_logits[np.arange(batch), y_batch] -= 1.0
        grad_logits /= batch
        # Backprop
        grad_W3 = h2_relu.T @ grad_logits + L2 * W3
        grad_b3 = grad_logits.sum(axis=0)
        grad_h2_relu = grad_logits @ W3.T
        grad_h2 = grad_h2_relu * (h2 > 0)
        grad_W2 = h1_relu.T @ grad_h2 + L2 * W2
        grad_b2 = grad_h2.sum(axis=0)
        grad_h1_relu = grad_h2 @ W2.T
        grad_h1 = grad_h1_relu * (h1 > 0)
        grad_W1 = flat.T @ grad_h1 + L2 * W1
        grad_b1 = grad_h1.sum(axis=0)
        grad_flat = grad_h1 @ W1.T
        grad_emb = grad_flat.reshape(batch, d, E)
        grad_token_emb = np.zeros_like(token_emb)
        np.add.at(grad_token_emb, X_batch, grad_emb)
        grad_pos_emb = grad_emb.sum(axis=0)
        grad_token_emb += L2 * token_emb
        grad_pos_emb += L2 * pos_emb
        grads = [grad_token_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
        return loss, grads

    # Train on tuning split to find best epoch
    best_val_acc = 0.0
    best_params = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_size)
        X_shuf = X_train[order]
        y_shuf = y_train[order]
        for s in range(0, train_size, BATCH):
            idx = slice(s, min(s+BATCH, train_size))
            X_batch = X_shuf[idx]
            y_batch = y_shuf[idx]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_logits, *_ = forward(X_val)
        val_preds = val_logits.argmax(axis=1)
        val_acc = (val_preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Restore best and retrain on full dataset for best_epoch+1 epochs
    params = best_params
    token_emb, pos_emb, W1, b1, W2, b2, W3, b3 = params
    full_epochs = best_epoch + 1
    for epoch in range(full_epochs):
        order = rng.permutation(n)
        X_shuf = X[order]
        y_shuf = y[order]
        for s in range(0, n, BATCH):
            idx = slice(s, min(s+BATCH, n))
            X_batch = X_shuf[idx]
            y_batch = y_shuf[idx]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build per-position lookup tables for the first layer
    # T[j, v] = (token_emb[v] + pos_emb[j]) @ W1[j*E:(j+1)*E, :]
    T = np.zeros((d, 256, H1), dtype=np.float32)
    for j in range(d):
        W1_j = W1[j*E:(j+1)*E, :]
        T[j] = (token_emb + pos_emb[j]) @ W1_j

    # Pack weights: magic, d, H1, H2, C; then T, b1, W2, b2, W3, b3
    magic = 0x4D4C5032  # "MLP2"
    out = struct.pack("<5i", magic, d, H1, H2, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()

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

static unsigned char *slurp(const char *path, long *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *size = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*size ? *size : 1);
    if (fread(buf, 1, *size, f) != (size_t)*size) {
        fprintf(stderr, "short read %s\n", path);
        exit(3);
    }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *data, uint32_t len) {
    unsigned char hdr[4] = {len & 0xFF, (len>>8)&0xFF, (len>>16)&0xFF, (len>>24)&0xFF};
    fwrite(hdr, 1, 4, f);
    fwrite(data, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wsize, isize = 0;
    int32_t *hdr = (int32_t *)slurp(argv[1], &wsize);
    if (wsize < 20 || hdr[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], H1 = hdr[2], H2 = hdr[3], C = hdr[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dimensions\n"); return 3; }

    long expected = 20L
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (wsize != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T   = (const float *)(hdr + 5);
    const float *b1  = T + (long)d * 256 * H1;
    const float *W2  = b1 + H1;
    const float *b2  = W2 + (long)H1 * H2;
    const float *W3  = b2 + H2;
    const float *b3  = W3 + (long)H2 * C;

    unsigned char *input = NULL;
    if (atol(argv[3]) > 0) {
        input = slurp(argv[2], &isize);
    }
    long N = atol(argv[3]);
    long pos = 0;

    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *acc3 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *rec = next_rec(input, isize, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc1 = b1
        memcpy(acc1, b1, H1 * sizeof(float));
        // add T[j][rec[j]]
        for (int j = 0; j < d; j++) {
            const float *tp = T + ((long)j * 256 + rec[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += tp[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (acc1[u] < 0.0f) acc1[u] = 0.0f;

        // acc2 = b2
        memcpy(acc2, b2, H2 * sizeof(float));
        // acc2 += acc1[u] * W2[u]
        for (int u = 0; u < H1; u++) {
            float a = acc1[u];
            if (a != 0.0f) {
                const float *w2u = W2 + (long)u * H2;
                for (int v = 0; v < H2; v++) acc2[v] += a * w2u[v];
            }
        }
        // ReLU
        for (int v = 0; v < H2; v++) if (acc2[v] < 0.0f) acc2[v] = 0.0f;

        // acc3 = b3
        memcpy(acc3, b3, C * sizeof(float));
        // acc3 += acc2[v] * W3[v]
        for (int v = 0; v < H2; v++) {
            float a = acc2[v];
            if (a != 0.0f) {
                const float *w3v = W3 + (long)v * C;
                for (int c = 0; c < C; c++) acc3[c] += a * w3v[c];
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc3[c] > acc3[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```