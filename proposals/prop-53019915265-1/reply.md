```hypothesis
Family: anocnn – a tiny 1D CNN on learned byte embeddings.  
The 64‑sample quantized sinusoids contain local anomalies (spikes, level shifts, frequency changes) that are best captured by short convolutional filters. A 4‑dim embedding per byte value compresses the 256‑symbol alphabet, then 16 filters of width 3 scan the sequence, followed by global max‑pooling and a 2‑class linear layer. This architecture is far more expressive than the linear baseline (label‑linear) while adding only ~1.3k parameters, so it should reach >0.98 dev accuracy at very low inference cost. If dev accuracy falls below 0.97 the hypothesis fails.
```

```python
"""anocnn: 1D CNN on byte embeddings for fixed-size byte label tasks.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on the last 20% of train.in)
EMB_DIM = 4
NUM_FILTERS = 16
KERNEL_SIZE = 3
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 100
SEED = 1
VAL_FRACTION = 0.2  # last 20% for validation

MAGIC = 0xA1B2C3D4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(arr, window_shape, axis=1):
    """numpy.lib.stride_tricks.sliding_window_view compatible shim."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    return swv(arr, window_shape, axis=axis)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation, first 80% for training
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_train, y_train = X_bytes[:train_size], y[:train_size]
    X_val, y_val = X_bytes[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    E = rng.normal(0, 0.1, (256, EMB_DIM)).astype(np.float32)
    W = rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL_SIZE)), (NUM_FILTERS, EMB_DIM, KERNEL_SIZE)).astype(np.float32)
    b = np.zeros(NUM_FILTERS, np.float32)
    V = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    c = np.zeros(C, np.float32)

    params = [E, W, b, V, c]
    param_names = ["E", "W", "b", "V", "c"]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch, training=True):
        """Returns logits and cache for backward."""
        B = X_batch.shape[0]
        emb = E[X_batch]                     # (B, 64, 4)
        windows = sliding_window_view(emb, KERNEL_SIZE, axis=1)  # (B, 62, 3, 4)
        # conv: (B, 62, 3, 4) @ (4, 3, F) -> (B, 62, F)
        W_t = W.transpose(1, 2, 0)           # (4, 3, F)
        conv_out = np.einsum('bwkc,ckf->bwf', windows, W_t) + b  # (B, 62, F)
        relu_out = np.maximum(conv_out, 0)
        pool_out = np.max(relu_out, axis=1)  # (B, F)
        logits = pool_out @ V + c            # (B, C)
        cache = (emb, windows, conv_out, relu_out, pool_out)
        return logits, cache

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, cache = forward(X_batch)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()

        # Gradient of loss w.r.t. logits
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # Backprop
        emb, windows, conv_out, relu_out, pool_out = cache

        # Linear layer
        dV = pool_out.T @ dlogits                     # (F, C)
        dc = dlogits.sum(axis=0)                      # (C,)
        dpool = dlogits @ V.T                         # (B, F)

        # Max pooling: route gradient to max positions
        drelu = np.zeros_like(relu_out)               # (B, 62, F)
        max_idx = np.argmax(relu_out, axis=1)         # (B, F)
        for f in range(NUM_FILTERS):
            drelu[np.arange(B), max_idx[:, f], f] = dpool[:, f]

        # ReLU
        dconv = drelu * (conv_out > 0)

        # Convolution
        db = dconv.sum(axis=(0, 1))                   # (F,)
        # dW: (B, 62, F) * (B, 62, 3, 4) -> sum over B,62 -> (3,4,F) -> transpose to (F,4,3)
        dW = np.einsum('bwf,bwkc->ckf', dconv, windows).transpose(2, 0, 1)  # (F,4,3)
        # demb: need to accumulate gradients for each position in emb
        demb = np.zeros_like(emb)                     # (B, 64, 4)
        for k in range(KERNEL_SIZE):
            # dconv[:, :, f] contributes to demb[:, k:k+62, :] via W[:, :, k]
            # demb[:, t+k, c] += sum_f dconv[:, t, f] * W[f, c, k]
            # We can do einsum: 'btf,fck->btkc' but careful with indices
            # Instead, loop over k (small)
            W_k = W[:, :, k]                          # (F, 4)
            # dconv (B, 62, F) @ W_k.T (F, 4) -> (B, 62, 4)
            grad_emb_k = dconv @ W_k.T                # (B, 62, 4)
            demb[:, k:k+62, :] += grad_emb_k

        # Embedding gradient: accumulate over batch and positions
        dE = np.zeros_like(E)
        np.add.at(dE, X_batch, demb)                  # (256, 4)

        grads = [dE, dW, db, dV, dc]
        return loss, grads

    def evaluate(X, y):
        logits, _ = forward(X, training=False)
        preds = logits.argmax(axis=1)
        return (preds == y).mean()

    # Training on train split with validation
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle
        perm = rng.permutation(train_size)
        X_shuf, y_shuf = X_train[perm], y_train[perm]
        epoch_loss = 0.0
        for i in range(0, train_size, BATCH):
            Xb = X_shuf[i:i+BATCH]
            yb = y_shuf[i:i+BATCH]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss * len(Xb)
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m[j] = beta1 * m[j] + (1 - beta1) * gr
                v[j] = beta2 * v[j] + (1 - beta2) * (gr * gr)
                m_hat = m[j] / (1 - beta1 ** t)
                v_hat = v[j] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        epoch_loss /= train_size

        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    params = [p.copy() for p in best_params]  # start from best
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        perm = rng.permutation(n)
        X_shuf, y_shuf = X_bytes[perm], y[perm]
        for i in range(0, n, BATCH):
            Xb = X_shuf[i:i+BATCH]
            yb = y_shuf[i:i+BATCH]
            _, grads = loss_and_grad(Xb, yb)
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m[j] = beta1 * m[j] + (1 - beta1) * gr
                v[j] = beta2 * v[j] + (1 - beta2) * (gr * gr)
                m_hat = m[j] / (1 - beta1 ** t)
                v_hat = v[j] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    E, W, b, V, c = params

    # Write weights.bin
    # Header: magic, d, EMB_DIM, NUM_FILTERS, KERNEL_SIZE, C
    header = struct.pack("<6i", MAGIC, d, EMB_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    # Data: E (256*EMB_DIM), W (NUM_FILTERS*EMB_DIM*KERNEL_SIZE), b (NUM_FILTERS), V (NUM_FILTERS*C), c (C)
    data = (E.astype("<f4").tobytes() +
            W.astype("<f4").tobytes() +
            b.astype("<f4").tobytes() +
            V.astype("<f4").tobytes() +
            c.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input: N records of 64 bytes each.
 * Output: N records of 1 byte (class 0 or 1). */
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
    if (nw < 24 || hd[0] != 0xA1B2C3D4) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], EMB_DIM = hd[2], NUM_FILTERS = hd[3], KERNEL_SIZE = hd[4], C = hd[5];
    if (d != 64 || EMB_DIM != 4 || NUM_FILTERS != 16 || KERNEL_SIZE != 3 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected_floats = 256L * EMB_DIM + NUM_FILTERS * EMB_DIM * KERNEL_SIZE + NUM_FILTERS + NUM_FILTERS * C + C;
    if (nw != 24 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E = p; p += 256 * EMB_DIM;
    const float *W = p; p += NUM_FILTERS * EMB_DIM * KERNEL_SIZE;
    const float *b = p; p += NUM_FILTERS;
    const float *V = p; p += NUM_FILTERS * C;
    const float *c = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float emb[64][4];
    float conv_out[62];
    float max_vals[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = E + xi[t] * EMB_DIM;
            for (int c = 0; c < 4; c++) emb[t][c] = e[c];
        }

        // Convolution + ReLU + max pooling per filter
        for (int f = 0; f < NUM_FILTERS; f++) {
            float maxv = -1e30f;
            for (int t = 0; t <= 64 - KERNEL_SIZE; t++) {
                float sum = b[f];
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    for (int c = 0; c < EMB_DIM; c++) {
                        sum += emb[t + kk][c] * W[f * EMB_DIM * KERNEL_SIZE + c * KERNEL_SIZE + kk];
                    }
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > maxv) maxv = relu;
            }
            max_vals[f] = maxv;
        }

        // Linear layer
        for (int cl = 0; cl < C; cl++) {
            float sum = c[cl];
            for (int f = 0; f < NUM_FILTERS; f++) {
                sum += max_vals[f] * V[f * C + cl];
            }
            logits[cl] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```