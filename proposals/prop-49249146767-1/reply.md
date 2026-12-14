```hypothesis
A small recurrent neural network (RNN) with byte embeddings processes the 16-byte context sequentially,
capturing local and medium-range character dependencies that n-gram models miss.
The model uses a single tanh layer (64 hidden units) and 32-dimensional embeddings, trained with Adam.
It should exceed the 0.5157 accuracy of label-kn because RNNs naturally model variable-length
sequential patterns without the sparsity issues of high-order n-grams. If dev accuracy stays below
0.50, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen after tuning on the last 20% of train.in)
EMB_DIM = 32
HIDDEN_DIM = 64
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 50
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    # Split into train (first 80%) and tuning (last 20%)
    n = X.shape[0]
    split = int(0.8 * n)
    train_X, train_y = X[:split], y[:split]
    tune_X, tune_y = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    def init_params():
        emb = (rng.uniform(-0.1, 0.1, (256, EMB_DIM))).astype(np.float32)
        W_xh = (rng.uniform(-1, 1, (EMB_DIM, HIDDEN_DIM)) * math.sqrt(6.0 / EMB_DIM)).astype(np.float32)
        W_hh = (rng.uniform(-1, 1, (HIDDEN_DIM, HIDDEN_DIM)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
        b_h = np.zeros(HIDDEN_DIM, np.float32)
        W_hy = (rng.uniform(-1, 1, (HIDDEN_DIM, C)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
        b_y = np.zeros(C, np.float32)
        return [emb, W_xh, W_hh, b_h, W_hy, b_y]

    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(x_batch, params):
        emb, W_xh, W_hh, b_h, W_hy, b_y = params
        batch_size = x_batch.shape[0]
        x_emb = emb[x_batch]  # (batch, 16, emb_dim)
        h = np.zeros((batch_size, HIDDEN_DIM), np.float32)
        h_states = [h.copy()]
        for t_step in range(d):
            x_t = x_emb[:, t_step, :]
            h = np.tanh(x_t @ W_xh + h @ W_hh + b_h)
            h_states.append(h.copy())
        logits = h @ W_hy + b_y
        return logits, h_states

    def loss_grad(logits, y_batch):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        batch_size = logits.shape[0]
        probs[np.arange(batch_size), y_batch] -= 1.0
        grad_logits = probs / batch_size
        log_probs = logits - max_logits - np.log(exp_logits.sum(axis=1, keepdims=True))
        loss = -log_probs[np.arange(batch_size), y_batch].mean()
        return loss, grad_logits

    def backward_batch(x_batch, y_batch, h_states, grad_logits, params):
        emb, W_xh, W_hh, b_h, W_hy, b_y = params
        batch_size = x_batch.shape[0]
        grad_W_hy = h_states[-1].T @ grad_logits
        grad_b_y = grad_logits.sum(axis=0)
        grad_h_next = grad_logits @ W_hy.T
        grad_W_xh = np.zeros_like(W_xh)
        grad_W_hh = np.zeros_like(W_hh)
        grad_b_h = np.zeros_like(b_h)
        grad_emb = np.zeros_like(emb)
        x_emb = emb[x_batch]
        for t_step in reversed(range(d)):
            h_t = h_states[t_step + 1]
            h_prev = h_states[t_step]
            grad_tanh = grad_h_next * (1 - h_t * h_t)
            x_t = x_emb[:, t_step, :]
            grad_W_xh += x_t.T @ grad_tanh
            grad_W_hh += h_prev.T @ grad_tanh
            grad_b_h += grad_tanh.sum(axis=0)
            grad_emb_t = grad_tanh @ W_xh.T
            for b in range(batch_size):
                token = x_batch[b, t_step]
                grad_emb[token] += grad_emb_t[b]
            grad_h_next = grad_tanh @ W_hh.T
        return [grad_emb, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]

    def adam_update(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
        new_params = []
        new_state = []
        for p, gr, (m, v) in zip(params, grads, state):
            m = beta1 * m + (1 - beta1) * gr
            v = beta2 * v + (1 - beta2) * (gr * gr)
            m_hat = m / (1 - beta1 ** (t + 1))
            v_hat = v / (1 - beta2 ** (t + 1))
            p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
            new_params.append(p)
            new_state.append((m, v))
        return new_params, new_state

    # Phase 1: train on train split, evaluate on tuning split to pick best epoch
    best_acc = -1.0
    best_epoch = 0
    best_params = None
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_X.shape[0])
        train_X_shuf = train_X[order]
        train_y_shuf = train_y[order]
        epoch_loss = 0.0
        num_batches = 0
        for s in range(0, train_X.shape[0], BATCH):
            x_batch = train_X_shuf[s:s + BATCH]
            y_batch = train_y_shuf[s:s + BATCH]
            logits, h_states = forward_batch(x_batch, params)
            loss, grad_logits = loss_grad(logits, y_batch)
            epoch_loss += loss
            num_batches += 1
            grads = backward_batch(x_batch, y_batch, h_states, grad_logits, params)
            t += 1
            params, state = adam_update(params, grads, state, t)
        # Evaluate on tuning set
        tune_logits, _ = forward_batch(tune_X, params)
        tune_preds = tune_logits.argmax(axis=1)
        acc = (tune_preds == tune_y).mean()
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Phase 2: retrain on all data for best_epoch epochs
    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    full_X, full_y = X, y
    for epoch in range(best_epoch):
        order = rng.permutation(full_X.shape[0])
        full_X_shuf = full_X[order]
        full_y_shuf = full_y[order]
        for s in range(0, full_X.shape[0], BATCH):
            x_batch = full_X_shuf[s:s + BATCH]
            y_batch = full_y_shuf[s:s + BATCH]
            logits, h_states = forward_batch(x_batch, params)
            loss, grad_logits = loss_grad(logits, y_batch)
            grads = backward_batch(x_batch, y_batch, h_states, grad_logits, params)
            t += 1
            params, state = adam_update(params, grads, state, t)

    # Write weights.bin: magic, d, emb_dim, hidden_dim, C, then all arrays in float32
    magic = 0x524E4E31  # 'RNN1'
    emb, W_xh, W_hh, b_h, W_hy, b_y = params
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN_DIM, C)
    out += emb.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], hidden_dim = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected number of floats
    long total_floats = 256L * emb_dim
                      + (long)emb_dim * hidden_dim
                      + (long)hidden_dim * hidden_dim
                      + hidden_dim
                      + (long)hidden_dim * C
                      + C;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_xh = emb + 256 * emb_dim;
    const float *W_hh = W_xh + (long)emb_dim * hidden_dim;
    const float *b_h = W_hh + (long)hidden_dim * hidden_dim;
    const float *W_hy = b_h + hidden_dim;
    const float *b_y = W_hy + (long)hidden_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden_dim, sizeof(float));
    float *logits = calloc(C, sizeof(float));
    float *x_emb = malloc(emb_dim * sizeof(float));
    float *tmp = malloc(hidden_dim * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, hidden_dim * sizeof(float));
        for (int t_step = 0; t_step < d; t_step++) {
            // embedding lookup
            const float *e = emb + xi[t_step] * emb_dim;
            // x_t @ W_xh
            for (int j = 0; j < hidden_dim; j++) {
                float sum = 0.0f;
                for (int k = 0; k < emb_dim; k++) sum += e[k] * W_xh[k * hidden_dim + j];
                tmp[j] = sum;
            }
            // h_{t-1} @ W_hh
            for (int j = 0; j < hidden_dim; j++) {
                float sum = 0.0f;
                for (int k = 0; k < hidden_dim; k++) sum += h[k] * W_hh[k * hidden_dim + j];
                tmp[j] += sum;
            }
            // add bias and tanh
            for (int j = 0; j < hidden_dim; j++) {
                h[j] = tanhf(tmp[j] + b_h[j]);
            }
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int j = 0; j < hidden_dim; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum + b_y[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```