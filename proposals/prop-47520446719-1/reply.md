```hypothesis
Family: label-rnn, a small recurrent neural network (RNN) with tanh activation.
Why: Character-level language modeling benefits from sequential processing; an RNN can capture variable-length dependencies within the fixed 16-byte context, mimicking the backoff behavior of Kneser-Ney but with learned representations. The model uses an embedding layer, a recurrent layer (hidden size 64), and an output layer.
Failure indication: If dev accuracy is below 0.45 or inference cost exceeds 200k Ir/item, the RNN does not provide a favorable trade-off versus Kneser-Ney.
```

```python
"""label-rnn: recurrent neural network for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Architecture: embedding (256->H), tanh RNN (H->H), linear (H->C). Adam optimizer.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (can be tuned on validation split)
H = 64               # hidden size
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30          # max epochs; early stopping on validation
PATIENCE = 5         # epochs without improvement before stop
L2 = 1e-5            # weight decay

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
    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    n_total = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n_total, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    # Split: last 20% for validation (tuning split)
    split = int(0.8 * n_total)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embedding: 256 x H
    scale = math.sqrt(3.0 / 256)
    E = (rng.uniform(-scale, scale, (256, H))).astype(np.float32)
    # W_hh: H x H
    scale = math.sqrt(3.0 / H)
    W_hh = (rng.uniform(-scale, scale, (H, H))).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    # W_hy: H x C
    scale = math.sqrt(3.0 / H)
    W_hy = (rng.uniform(-scale, scale, (H, C))).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    params = [E, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        h = np.zeros((B, H), dtype=np.float32)
        for step in range(d):
            x = X_batch[:, step]  # (B,)
            e = E[x]              # (B, H)
            h = np.tanh(e + h @ W_hh + b_h)
        logits = h @ W_hy + b_y   # (B, C)
        return logits, h

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, h = forward(X_batch)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Loss
        ce = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # L2 regularization
        l2_loss = 0.5 * L2 * sum((p*p).sum() for p in params)
        loss = ce + l2_loss
        # Gradients
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Output layer
        dW_hy = h.T @ dlogits + L2 * W_hy
        db_y = dlogits.sum(axis=0)
        dh = dlogits @ W_hy.T  # (B, H)
        # Backprop through time
        dE = np.zeros_like(E)
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        for step in reversed(range(d)):
            x = X_batch[:, step]
            # tanh derivative
            dtanh = dh * (1 - h * h)  # h is from forward; we need to recompute or store.
            # To avoid storing all h, we recompute forward for each step? For simplicity, we store h per step.
            # We'll store h_seq during forward.
            pass
        # We'll implement a more efficient version by storing h_seq.

        return loss, (dE, dW_hh, db_h, dW_hy, db_y)

    # We need to store h_seq for BPTT. Let's rewrite forward to return h_seq.
    def forward_seq(X_batch):
        B = X_batch.shape[0]
        h = np.zeros((B, H), dtype=np.float32)
        h_seq = np.zeros((d, B, H), dtype=np.float32)
        for step in range(d):
            x = X_batch[:, step]
            e = E[x]
            h = np.tanh(e + h @ W_hh + b_h)
            h_seq[step] = h
        logits = h @ W_hy + b_y
        return logits, h_seq

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, h_seq = forward_seq(X_batch)
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        ce = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        l2_loss = 0.5 * L2 * sum((p*p).sum() for p in params)
        loss = ce + l2_loss

        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        dW_hy = h_seq[-1].T @ dlogits + L2 * W_hy
        db_y = dlogits.sum(axis=0)
        dh = dlogits @ W_hy.T  # (B, H)

        dE = np.zeros_like(E)
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)

        for step in reversed(range(d)):
            h = h_seq[step]
            dtanh = dh * (1 - h * h)
            # gradient wrt b_h
            db_h += dtanh.sum(axis=0)
            # gradient wrt W_hh
            if step == 0:
                h_prev = np.zeros_like(h)
            else:
                h_prev = h_seq[step-1]
            dW_hh += h_prev.T @ dtanh
            # gradient wrt embedding
            x = X_batch[:, step]
            np.add.at(dE, x, dtanh)
            # propagate to previous step
            dh = dtanh @ W_hh.T

        dW_hh += L2 * W_hh
        return loss, (dE, dW_hh, db_h, dW_hy, db_y)

    def accuracy(X_data, y_data):
        correct = 0
        for s in range(0, len(X_data), BATCH):
            Xb = X_data[s:s+BATCH]
            yb = y_data[s:s+BATCH]
            logits, _ = forward_seq(Xb)
            pred = logits.argmax(axis=1)
            correct += (pred == yb).sum()
        return correct / len(X_data)

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        # Shuffle training data
        order = rng.permutation(n_train)
        X_train_shuf = X_train[order]
        y_train_shuf = y_train[order]

        epoch_loss = 0.0
        n_batches = 0
        for s in range(0, n_train, BATCH):
            Xb = X_train_shuf[s:s+BATCH]
            yb = y_train_shuf[s:s+BATCH]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            n_batches += 1
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        val_acc = accuracy(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= PATIENCE:
            break

    # Retrain on full dataset for best_epoch epochs
    if best_params is not None:
        params = best_params
        # Reinitialize Adam state
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(best_epoch):
            order = rng.permutation(n_total)
            X_shuf = X[order]
            y_shuf = y[order]
            for s in range(0, n_total, BATCH):
                Xb = X_shuf[s:s+BATCH]
                yb = y_shuf[s:s+BATCH]
                loss, grads = loss_and_grad(Xb, yb)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * gr
                    v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                    m_hat = m[i] / (1 - beta1 ** t)
                    v_hat = v[i] / (1 - beta2 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    E, W_hh, b_h, W_hy, b_y = params

    # Write weights.bin
    # Magic: 0x524E4E31 (RNN1), d, H, C
    magic = 0x524E4E31
    header = struct.pack("<4i", magic, d, H, C)
    # All arrays are float32 little-endian
    out = bytearray()
    out += header
    out += E.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    // Expected size: header(16) + E(256*H*4) + W_hh(H*H*4) + b_h(H*4) + W_hy(H*C*4) + b_y(C*4)
    long expected = 16L + 4L * (256L * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *E = p; p += 256L * H;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *e = E + (size_t)byte * H;
            // h_new = tanh(e + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = e[j] + b_h[j];
                for (int k = 0; k < H; k++) {
                    sum += h[k] * W_hh[(size_t)k * H + j];
                }
                h_new[j] = tanhf(sum);
            }
            // swap
            float *tmp = h; h = h_new; h_new = tmp;
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) {
                sum += h[j] * W_hy[(size_t)j * C + c];
            }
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