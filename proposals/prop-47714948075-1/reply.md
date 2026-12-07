```hypothesis
The proposed family uses shared byte embeddings (256 x E) plus learned positional embeddings (16 x E), concatenated across the 16-byte context, followed by a one-hidden-layer ReLU MLP. This reduces parameters vs. per-position tables, enabling better generalization on the small tinyshakespeare dataset, and should beat the strong Kneser-Ney baseline (dev 0.5157). If dev accuracy does not exceed 0.5157, the shared embedding assumption is too restrictive for this task.
```

```python
"""Positional Embedding MLP family for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: shared byte embeddings + positional embeddings -> concat -> ReLU MLP -> softmax.
Hyperparameters chosen on last 20% of train.in, then retrained on all train."""
import json, math, struct, sys, itertools

import numpy as np

# Fixed hyperparameter search space (small for 20 min limit)
SEARCH_SPACE = {
    "E": [16, 32, 48],          # embedding size
    "H": [64, 128, 192],        # hidden size
    "LR": [1e-3, 3e-3],         # learning rate
    "L2": [1e-4, 1e-5],         # weight decay
    "BATCH": [64, 128],
    "EPOCHS_SEARCH": 15,        # epochs per config during search
    "EPOCHS_FULL": 60,          # epochs for final training
    "SEED": 1,
}

MAGIC = 0x50454D4C  # "PEML"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def one_hot(indices, depth):
    n = len(indices)
    oh = np.zeros((n, depth), dtype=np.float32)
    oh[np.arange(n), indices] = 1.0
    return oh

def softmax_cross_entropy_grad(logits, targets):
    """Return gradient of softmax cross-entropy w.r.t logits, averaged over batch."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)

def evaluate(model, X, y):
    logits = model.forward(X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

class Model:
    def __init__(self, d, C, E, H, rng):
        self.d, self.C, self.E, self.H = d, C, E, H
        # embeddings
        self.byte_emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
        self.pos_emb  = (rng.uniform(-1, 1, (d, E))   * math.sqrt(6.0 / (d + E))).astype(np.float32)
        # MLP
        in_dim = d * E
        self.W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(H, dtype=np.float32)
        self.W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.b2 = np.zeros(C, dtype=np.float32)
        # Adam state
        self.params = [self.byte_emb, self.pos_emb, self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):  # X: (N, d) uint8
        N = X.shape[0]
        # embed each position: (N, d, E)
        byte_emb = self.byte_emb[X]          # (N, d, E)
        pos_emb = self.pos_emb[None, :, :]   # (1, d, E)
        x = byte_emb + pos_emb               # (N, d, E)
        x = x.reshape(N, -1)                 # (N, d*E)
        # hidden layer
        h = x @ self.W1 + self.b1
        h = np.maximum(h, 0, dtype=np.float32)  # ReLU
        # output
        logits = h @ self.W2 + self.b2
        return logits

    def backward(self, X, y, grad_logits, lr, l2):
        N = X.shape[0]
        # embeddings
        byte_emb = self.byte_emb[X]          # (N, d, E)
        pos_emb = self.pos_emb[None, :, :]   # (1, d, E)
        x = byte_emb + pos_emb               # (N, d, E)
        x_flat = x.reshape(N, -1)            # (N, d*E)
        # hidden layer
        h_pre = x_flat @ self.W1 + self.b1
        h = np.maximum(h_pre, 0, dtype=np.float32)
        # grads for output layer
        grad_W2 = h.T @ grad_logits
        grad_b2 = grad_logits.sum(axis=0)
        # grad for hidden layer
        grad_h = grad_logits @ self.W2.T
        grad_h[h_pre <= 0] = 0.0  # ReLU derivative
        # grad for W1, b1
        grad_W1 = x_flat.T @ grad_h
        grad_b1 = grad_h.sum(axis=0)
        # grad for embeddings (need to backprop through concat)
        grad_x_flat = grad_h @ self.W1.T      # (N, d*E)
        grad_x = grad_x_flat.reshape(N, self.d, self.E)  # (N, d, E)
        # byte_emb grad: accumulate over positions
        grad_byte_emb = np.zeros_like(self.byte_emb)
        np.add.at(grad_byte_emb, X, grad_x)
        # pos_emb grad: sum over batch
        grad_pos_emb = grad_x.sum(axis=0)

        grads = [grad_byte_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]
        # Adam update with L2 on weights (not biases/embeddings)
        self.t += 1
        beta1, beta2 = 0.9, 0.999
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            if i in (2, 4):  # W1, W2
                gr = gr + l2 * p
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * gr
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (gr * gr)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def pack_weights(self):
        """Serialize to bytes: magic, d, E, H, C, then arrays in order."""
        header = struct.pack("<5i", MAGIC, self.d, self.E, self.H, self.C)
        arrays = [
            self.byte_emb.astype("<f4"),
            self.pos_emb.astype("<f4"),
            self.W1.astype("<f4"),
            self.b1.astype("<f4"),
            self.W2.astype("<f4"),
            self.b2.astype("<f4"),
        ]
        return header + b"".join(arr.tobytes() for arr in arrays)

def train_model(model, X, y, lr, l2, batch, epochs, rng):
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            logits = model.forward(xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            model.backward(xb, yb, grad_logits, lr, l2)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load all data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    split = int(0.8 * n)
    # deterministic split: last 20% is tuning
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEARCH_SPACE["SEED"])
    best_acc = -1.0
    best_cfg = None
    best_model = None

    # Hyperparameter search
    for E, H, LR, L2, BATCH in itertools.product(
        SEARCH_SPACE["E"], SEARCH_SPACE["H"], SEARCH_SPACE["LR"],
        SEARCH_SPACE["L2"], SEARCH_SPACE["BATCH"]
    ):
        model = Model(d, C, E, H, rng)
        train_model(model, X_train, y_train, LR, L2, BATCH, SEARCH_SPACE["EPOCHS_SEARCH"], rng)
        acc = evaluate(model, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_cfg = (E, H, LR, L2, BATCH)
            best_model = model
        print(f"cfg E={E} H={H} LR={LR} L2={L2} BATCH={BATCH} -> tune acc={acc:.4f}", file=sys.stderr)

    print(f"Best config: E={best_cfg[0]} H={best_cfg[1]} LR={best_cfg[2]} L2={best_cfg[3]} BATCH={best_cfg[4]} acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    E, H, LR, L2, BATCH = best_cfg
    final_model = Model(d, C, E, H, rng)
    train_model(final_model, X_all, y_all, LR, L2, BATCH, SEARCH_SPACE["EPOCHS_FULL"], rng)

    # Write weights
    with open(sys.argv[4], "wb") as f:
        f.write(final_model.pack_weights())

if __name__ == "__main__":
    main()
```

```c
/* Positional Embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte class index. */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x50454D4C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20
        + 256L * E * 4
        + d * E * 4
        + (long)d * E * H * 4
        + H * 4
        + (long)H * C * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *byte_emb = (const float *)(wb + 20);
    const float *pos_emb  = byte_emb + 256L * E;
    const float *W1       = pos_emb + d * E;
    const float *b1       = W1 + (long)d * E * H;
    const float *W2       = b1 + H;
    const float *b2       = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // build concatenated embedding
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + (long)xi[j] * E;
            const float *pe = pos_emb + (long)j * E;
            float *out = concat + (long)j * E;
            for (int e = 0; e < E; e++) out[e] = be[e] + pe[e];
        }
        // hidden layer: concat * W1 + b1, ReLU
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * E; idx++) sum += concat[idx] * W1[(long)idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer: hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```