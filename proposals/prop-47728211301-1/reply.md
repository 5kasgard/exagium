```hypothesis
We propose a simple recurrent neural network (SRN) with shared byte embeddings. The sequential nature of text makes RNNs a natural fit, and the small context (16 bytes) allows a tiny hidden state (64 units) to capture dependencies that n-grams miss, potentially exceeding 0.5157 accuracy. If the model underfits (dev accuracy < 0.40), the hypothesis fails.
```

```python
"""SRN family for next-byte prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Shared embedding (256 x E), vanilla RNN (E->H, H->H, tanh), linear output (H->C). Adam lr 1e-3, L2 1e-4,
batch 64, early stopping on last 20% of train.in (patience 5), then retrain on all data for best epoch.
Exported weights: magic 0x524E4E01, d, E, H, C; float32 embed[256*E], Wxh[E*H], Whh[H*H], bh[H], Why[H*C], by[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EMBED_DIM = 32
HIDDEN_DIM = 64
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    return loss, probs

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_epoch(X, y, params, state, rng, is_train=True):
    n = X.shape[0]
    order = rng.permutation(n) if is_train else np.arange(n)
    total_loss, total_acc, total_batches = 0.0, 0.0, 0
    embed, Wxh, Whh, bh, Why, by = params
    dembed, dWxh, dWhh, dbh, dWhy, dby = [np.zeros_like(p) for p in params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = state[0]
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        bsz = xb.shape[0]
        # forward
        h = np.zeros((bsz, HIDDEN_DIM), np.float32)
        h_seq = [h.copy()]
        for t_step in range(16):
            e = embed[xb[:, t_step]]  # (bsz, E)
            a = e @ Wxh + h @ Whh + bh
            h = np.tanh(a)
            h_seq.append(h.copy())
        logits = h @ Why + by
        loss, probs = softmax_cross_entropy(logits, yb)
        acc = accuracy(logits, yb)
        total_loss += loss * bsz
        total_acc += acc * bsz
        total_batches += bsz
        if not is_train:
            continue
        # backward
        dlogits = probs
        dlogits[np.arange(bsz), yb] -= 1.0
        dlogits /= bsz
        dWhy += h_seq[-1].T @ dlogits
        dby += dlogits.sum(axis=0)
        dh = dlogits @ Why.T
        for t_step in reversed(range(16)):
            h_prev = h_seq[t_step]
            h_curr = h_seq[t_step + 1]
            da = dh * (1.0 - h_curr * h_curr)
            dbh += da.sum(axis=0)
            dWhh += h_prev.T @ da
            e = embed[xb[:, t_step]]
            dWxh += e.T @ da
            dh = da @ Whh.T
            np.add.at(dembed, xb[:, t_step], da @ Wxh.T)
        # L2 regularization
        dWxh += L2 * Wxh
        dWhh += L2 * Whh
        dWhy += L2 * Why
        dembed += L2 * embed
        # Adam update
        t += 1
        grads = [dembed, dWxh, dWhh, dbh, dWhy, dby]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] *= 0.9; m[i] += 0.1 * gr
            v[i] *= 0.999; v[i] += 0.001 * gr * gr
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            gr.fill(0.0)
    state[0] = t
    return total_loss / total_batches, total_acc / total_batches

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # initialize
    embed = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Wxh = (rng.uniform(-1, 1, (EMBED_DIM, HIDDEN_DIM)) * math.sqrt(6.0 / EMBED_DIM)).astype(np.float32)
    Whh = (rng.uniform(-1, 1, (HIDDEN_DIM, HIDDEN_DIM)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
    bh = np.zeros(HIDDEN_DIM, np.float32)
    Why = (rng.uniform(-1, 1, (HIDDEN_DIM, C)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
    by = np.zeros(C, np.float32)
    params = [embed, Wxh, Whh, bh, Why, by]
    state = [0]  # Adam step counter

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc = train_epoch(X_train, y_train, params, state, rng, is_train=True)
        val_loss, val_acc = train_epoch(X_val, y_val, params, state, rng, is_train=False)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= PATIENCE:
            break

    # retrain on full data for best_epoch epochs
    rng = np.random.default_rng(SEED)
    embed, Wxh, Whh, bh, Why, by = best_params
    params = [embed, Wxh, Whh, bh, Why, by]
    state = [0]
    for epoch in range(best_epoch):
        train_epoch(X, y, params, state, rng, is_train=True)

    # save weights
    magic = 0x524E4E01
    out = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_DIM, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* SRN inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *embed = (const float *)(hd + 5);
    const float *Wxh = embed + 256L * E;
    const float *Whh = Wxh + (long)E * H;
    const float *bh = Whh + (long)H * H;
    const float *Why = bh + H;
    const float *by = Why + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(float) * H);
        for (int t = 0; t < d; t++) {
            const float *e = embed + (long)xi[t] * E;
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wxh[(long)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[(long)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            float *tmp = h; h = h_new; h_new = tmp;
        }
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```