```hypothesis
We propose a "label-rnn" family: a small recurrent neural network with shared embeddings, tanh hidden units, and a linear output. It processes the 16-byte context sequentially, capturing longer-range dependencies than n-grams. With 65-class vocabulary, 64-dimensional embeddings, and 128 hidden units, it has ~37k parameters. Trained with Adam on the full training set after hyperparameter selection on the last 20% tuning split, it should exceed the 0.5157 accuracy of interpolated Kneser-Ney. If it fails to reach 0.50, the hypothesis is disproven.
```

```python
"""label-rnn: a small recurrent neural network for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: shared embeddings (65 vocab -> E), 1-layer tanh RNN (H hidden), linear output (H -> 65).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x524E4E01, vocab_size, E, H, seq_len; vocab_bytes[65]; then float32 arrays
embeddings[V,E], W_xh[H,E], W_hh[H,H], b_h[H], W_hy[V,H], b_y[V]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 20
SAMPLES = 600000  # for epoch ceiling

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_vocab_map(class_chars):
    """Map each character byte to 0..V-1."""
    vocab = [ord(c) for c in class_chars]
    mp = {b: i for i, b in enumerate(vocab)}
    return vocab, mp

def to_indices(byte_records, vocab_map, seq_len):
    n = len(byte_records)
    X = np.zeros((n, seq_len), dtype=np.int32)
    for i, rec in enumerate(byte_records):
        for j, b in enumerate(rec):
            X[i, j] = vocab_map.get(b, 0)
    return X

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)

def cross_entropy_loss(probs, y):
    return -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()

def accuracy(probs, y):
    return (probs.argmax(axis=1) == y).mean()

class RNN:
    def __init__(self, V, E, H, seq_len, lr=0.01, l2=1e-4, seed=SEED):
        self.V, self.E, self.H, self.seq_len = V, E, H, seq_len
        self.lr, self.l2 = lr, l2
        rng = np.random.default_rng(seed)
        # embeddings
        self.Emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / V)).astype(np.float32)
        # RNN weights
        self.W_xh = (rng.uniform(-1, 1, (H, E)) * math.sqrt(6.0 / E)).astype(np.float32)
        self.W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.b_h  = np.zeros(H, np.float32)
        # output
        self.W_hy = (rng.uniform(-1, 1, (V, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.b_y  = np.zeros(V, np.float32)
        # Adam state
        self.params = [self.Emb, self.W_xh, self.W_hh, self.b_h, self.W_hy, self.b_y]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X_idx):
        """X_idx: (batch, seq_len) int32. Returns logits (batch, V), cache for backward."""
        batch = X_idx.shape[0]
        # embeddings
        X_emb = self.Emb[X_idx]  # (batch, seq_len, E)
        h = np.zeros((batch, self.H), np.float32)
        h_list = [h.copy()]
        pre_list = []
        for t in range(self.seq_len):
            x_t = X_emb[:, t, :]  # (batch, E)
            pre = x_t @ self.W_xh.T + h @ self.W_hh.T + self.b_h  # (batch, H)
            h = np.tanh(pre)
            h_list.append(h.copy())
            pre_list.append(pre)
        logits = h @ self.W_hy.T + self.b_y  # (batch, V)
        cache = (X_idx, X_emb, h_list, pre_list)
        return logits, cache

    def backward(self, cache, y, probs):
        """Compute gradients for all params. Returns list of grads in same order as self.params."""
        X_idx, X_emb, h_list, pre_list = cache
        batch = X_idx.shape[0]
        # dlogits = probs - one_hot(y)
        dlogits = probs.copy()
        dlogits[np.arange(batch), y] -= 1.0
        dlogits /= batch

        # output layer grads
        h_last = h_list[-1]  # (batch, H)
        dW_hy = dlogits.T @ h_last + self.l2 * self.W_hy
        db_y = dlogits.sum(axis=0)
        dh = dlogits @ self.W_hy  # (batch, H)

        # RNN grads
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)
        dEmb = np.zeros_like(self.Emb)

        for t in reversed(range(self.seq_len)):
            h_t = h_list[t+1]
            pre_t = pre_list[t]
            h_prev = h_list[t]
            x_t = X_emb[:, t, :]
            idx_t = X_idx[:, t]

            dpre = dh * (1 - h_t * h_t)  # derivative of tanh
            db_h += dpre.sum(axis=0)
            dW_xh += dpre.T @ x_t + self.l2 * self.W_xh
            dW_hh += dpre.T @ h_prev + self.l2 * self.W_hh
            dh = dpre @ self.W_hh  # propagate to previous h

            # embedding grads
            # dEmb[idx_t] += dpre @ self.W_xh
            # vectorized via one-hot
            one_hot = np.zeros((batch, self.V), np.float32)
            one_hot[np.arange(batch), idx_t] = 1.0
            dEmb += one_hot.T @ (dpre @ self.W_xh)

        grads = [dEmb, dW_xh, dW_hh, db_h, dW_hy, db_y]
        return grads

    def update(self, grads):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def evaluate(self, X, y):
        logits, _ = self.forward(X)
        probs = softmax(logits)
        return accuracy(probs, y), cross_entropy_loss(probs, y)

    def get_weights(self):
        return self.params

def train_model(config, X_tr, y_tr, X_val, y_val):
    V = 65
    seq_len = 16
    model = RNN(V, config['E'], config['H'], seq_len, lr=config['lr'], seed=SEED)
    n = X_tr.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    max_epochs = min(config['epochs'], math.ceil(SAMPLES / n))
    best_val_acc = 0.0
    best_params = None
    for epoch in range(max_epochs):
        order = np.random.default_rng(SEED + epoch).permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = model.forward(Xb)
            probs = softmax(logits)
            grads = model.backward(cache, yb, probs)
            model.update(grads)
        val_acc, _ = model.evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in model.get_weights()]
    return best_val_acc, best_params

def main():
    card = json.load(open(sys.argv[1]))
    V = card["classes"]
    seq_len = card["input"]["bytes"]
    class_chars = card["class_chars"]
    vocab_bytes, vocab_map = build_vocab_map(class_chars)

    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = to_indices(X_bytes, vocab_map, seq_len)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    for i, v in enumerate(y):
        if v not in vocab_map:
            y[i] = 0
        else:
            y[i] = vocab_map[v]

    n = len(X)
    split = n - n // 5  # last 20% for tuning
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Hyperparameter grid (chosen on tuning split)
    configs = [
        {"E": 64, "H": 128, "lr": 0.005, "epochs": 20},
        {"E": 64, "H": 128, "lr": 0.01, "epochs": 15},
        {"E": 32, "H": 64, "lr": 0.01, "epochs": 20},
    ]

    best_acc = -1.0
    best_cfg = None
    best_params = None
    for cfg in configs:
        np.random.seed(SEED)
        acc, params = train_model(cfg, X_tr, y_tr, X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config
    np.random.seed(SEED)
    model = RNN(V, best_cfg['E'], best_cfg['H'], seq_len, lr=best_cfg['lr'], seed=SEED)
    model.params = best_params  # start from best tuning params? Actually retrain from scratch on full data.
    # Better to retrain from scratch on full data for same epochs.
    model = RNN(V, best_cfg['E'], best_cfg['H'], seq_len, lr=best_cfg['lr'], seed=SEED)
    n_full = len(X)
    max_epochs = min(best_cfg['epochs'], math.ceil(SAMPLES / n_full))
    for epoch in range(max_epochs):
        order = np.random.default_rng(SEED + epoch).permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = model.forward(Xb)
            probs = softmax(logits)
            grads = model.backward(cache, yb, probs)
            model.update(grads)

    # Save weights
    Emb, W_xh, W_hh, b_h, W_hy, b_y = model.get_weights()
    magic = 0x524E4E01
    header = struct.pack("<5i", magic, V, best_cfg['E'], best_cfg['H'], seq_len)
    vocab_blob = bytes(vocab_bytes)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(vocab_blob)
        f.write(Emb.astype("<f4").tobytes())
        f.write(W_xh.astype("<f4").tobytes())
        f.write(W_hh.astype("<f4").tobytes())
        f.write(b_h.astype("<f4").tobytes())
        f.write(W_hy.astype("<f4").tobytes())
        f.write(b_y.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * RNN with shared embeddings, tanh hidden, linear output. */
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
    unsigned char *w = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)w;
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int V = hd[1], E = hd[2], H = hd[3], seq_len = hd[4];
    if (V != 65 || seq_len != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    unsigned char *vocab_bytes = w + 20;
    unsigned char byte_to_idx[256];
    for (int i = 0; i < 256; i++) byte_to_idx[i] = 0;
    for (int i = 0; i < V; i++) byte_to_idx[vocab_bytes[i]] = (unsigned char)i;

    float *Emb = (float *)(vocab_bytes + V);
    float *W_xh = Emb + (long)V * E;
    float *W_hh = W_xh + (long)H * E;
    float *b_h  = W_hh + (long)H * H;
    float *W_hy = b_h + H;
    float *b_y  = W_hy + (long)V * H;

    long expected = 20 + V + 4L * ((long)V*E + (long)H*E + (long)H*H + H + (long)V*H + V);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != seq_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, seq_len); return 3; }

        float *h = calloc(H, sizeof(float));
        float *h_new = malloc(H * sizeof(float));
        float *pre = malloc(H * sizeof(float));

        for (int t = 0; t < seq_len; t++) {
            int idx = byte_to_idx[xi[t]];
            float *e = Emb + (long)idx * E;
            // pre = e * W_xh^T + h * W_hh^T + b_h
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_xh[(long)j * E + k];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[(long)j * H + k];
                pre[j] = sum;
                h_new[j] = tanhf(sum);
            }
            float *tmp = h; h = h_new; h_new = tmp;
        }

        // logits = h * W_hy^T + b_y
        float best_score = -1e30f;
        int best_idx = 0;
        for (int c = 0; c < V; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)c * H + j];
            if (sum > best_score) { best_score = sum; best_idx = c; }
        }
        out_byte = (unsigned char)best_idx;
        put_rec(stdout, &out_byte, 1);

        free(h); free(h_new); free(pre);
    }
    return 0;
}
```