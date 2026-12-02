```hypothesis
Family: label-mlp-embed — a multi-layer perceptron with shared byte embeddings and two hidden ReLU layers.
Why it should beat label-kn: Character-level prediction benefits from distributed representations that capture similarities between characters (e.g., vowels, consonants) and non-linear interactions across the 16-byte context. An MLP with embeddings can learn such features, while Kneser-Ney only uses exact n-gram counts. The model is still small enough for fast inference.
Falsification: If dev accuracy does not exceed 0.52 (label-kn achieves 0.5157), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"emb_dim": 32, "hidden": [128, 64], "lr": 1e-3, "epochs_tune": 20, "epochs_full": 40},
    {"emb_dim": 64, "hidden": [256, 128], "lr": 1e-3, "epochs_tune": 20, "epochs_full": 40},
    {"emb_dim": 64, "hidden": [128, 64], "lr": 3e-3, "epochs_tune": 20, "epochs_full": 40},
]
BATCH = 64
L2 = 1e-4
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class MLP:
    def __init__(self, vocab_size, context_len, emb_dim, hidden_sizes, num_classes, rng):
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.emb_dim = emb_dim
        self.hidden_sizes = hidden_sizes
        self.num_classes = num_classes
        self.rng = rng
        # Parameters: [emb, W1, b1, W2, b2, W_out, b_out]
        self.params = []
        self.grads = []
        self.m = []
        self.v = []
        # Embedding
        emb = rng.uniform(-0.1, 0.1, (vocab_size, emb_dim)).astype(np.float32)
        self.params.append(emb); self.grads.append(np.zeros_like(emb))
        self.m.append(np.zeros_like(emb)); self.v.append(np.zeros_like(emb))
        # Hidden layers
        prev = context_len * emb_dim
        for h in hidden_sizes:
            W = rng.uniform(-1, 1, (prev, h)).astype(np.float32) * math.sqrt(6.0 / prev)
            b = np.zeros(h, np.float32)
            self.params.append(W); self.grads.append(np.zeros_like(W))
            self.m.append(np.zeros_like(W)); self.v.append(np.zeros_like(W))
            self.params.append(b); self.grads.append(np.zeros_like(b))
            self.m.append(np.zeros_like(b)); self.v.append(np.zeros_like(b))
            prev = h
        # Output layer
        W = rng.uniform(-1, 1, (prev, num_classes)).astype(np.float32) * math.sqrt(6.0 / prev)
        b = np.zeros(num_classes, np.float32)
        self.params.append(W); self.grads.append(np.zeros_like(W))
        self.m.append(np.zeros_like(W)); self.v.append(np.zeros_like(W))
        self.params.append(b); self.grads.append(np.zeros_like(b))
        self.m.append(np.zeros_like(b)); self.v.append(np.zeros_like(b))

    def forward(self, X, store=True):
        # X: (batch, context_len) uint8
        batch = X.shape[0]
        # Embedding lookup
        emb = self.params[0][X]  # (batch, context_len, emb_dim)
        flat = emb.reshape(batch, -1)  # (batch, context_len*emb_dim)
        acts = [flat]
        # Hidden layers
        idx = 1
        for _ in self.hidden_sizes:
            W = self.params[idx]; b = self.params[idx+1]
            pre = flat @ W + b
            flat = np.maximum(pre, 0)
            if store:
                acts.append(pre)  # store pre-activation for ReLU gradient
                acts.append(flat)
            idx += 2
        # Output
        W_out = self.params[idx]; b_out = self.params[idx+1]
        logits = flat @ W_out + b_out
        if store:
            acts.append(logits)
        return logits, acts

    def backward(self, X, y, acts):
        batch = X.shape[0]
        # dlogits = softmax - one_hot
        logits = acts[-1]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y] -= 1.0
        dlogits = probs / batch  # (batch, C)

        idx = len(self.params) - 1
        # Output layer grads
        h_last = acts[-2]
        self.grads[idx] += dlogits.sum(axis=0)  # b_out
        self.grads[idx-1] += h_last.T @ dlogits  # W_out
        # Add L2
        self.grads[idx-1] += L2 * self.params[idx-1]

        dh = dlogits @ self.params[idx].T  # (batch, last_hidden)

        # Hidden layers backward
        act_idx = len(acts) - 3  # points to last hidden activation (post-ReLU)
        for layer in range(len(self.hidden_sizes)-1, -1, -1):
            # ReLU gradient
            pre = acts[act_idx]  # pre-activation
            dh *= (pre > 0).astype(np.float32)
            act_idx -= 1
            h_prev = acts[act_idx]  # previous layer activation (post-ReLU or flat)
            act_idx -= 1
            # Gradients
            self.grads[idx-1] += dh.sum(axis=0)  # bias
            self.grads[idx-2] += h_prev.T @ dh  # weight
            self.grads[idx-2] += L2 * self.params[idx-2]
            dh = dh @ self.params[idx-2].T
            idx -= 2

        # Embedding gradient
        demb_flat = dh.reshape(batch, self.context_len, self.emb_dim)
        # X is (batch, context_len)
        np.add.at(self.grads[0], X, demb_flat)

    def zero_grads(self):
        for g in self.grads:
            g.fill(0.0)

    def adam_step(self, t, lr):
        for i, (p, gr, m, v) in enumerate(zip(self.params, self.grads, self.m, self.v)):
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(model, X, y):
    logits, _ = model.forward(X, store=False)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(model, X_tr, y_tr, X_val, y_val, epochs, lr):
    n = X_tr.shape[0]
    t = 0
    for ep in range(epochs):
        order = model.rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            model.zero_grads()
            logits, acts = model.forward(xb)
            model.backward(xb, yb, acts)
            t += 1
            model.adam_step(t, lr)
    val_acc = accuracy(model, X_val, y_val)
    return val_acc

def save_weights(model, path):
    # Magic: 0x4D4C5031 ('MLP1')
    vocab_size = model.vocab_size
    context_len = model.context_len
    emb_dim = model.emb_dim
    hidden_sizes = model.hidden_sizes
    num_classes = model.num_classes
    num_hidden = len(hidden_sizes)
    header = struct.pack("<8I", 0x4D4C5031, 1, vocab_size, context_len, emb_dim, num_hidden,
                         hidden_sizes[0], hidden_sizes[1] if num_hidden>1 else 0, num_classes)
    # Weights order: emb, W1, b1, W2, b2, W_out, b_out
    data = header
    for p in model.params:
        data += p.astype("<f4").tobytes()
    open(path, "wb").write(data)

def main():
    card = json.load(open(sys.argv[1]))
    context_len = card["input"]["bytes"]
    num_classes = card["classes"]
    vocab_size = 256

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, context_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Grid search on tuning split
    best_acc = -1.0
    best_cfg = None
    best_model = None
    for i, cfg in enumerate(GRID):
        rng = np.random.default_rng(SEED + i)
        model = MLP(vocab_size, context_len, cfg["emb_dim"], cfg["hidden"], num_classes, rng)
        acc = train_model(model, X_tr, y_tr, X_val, y_val, cfg["epochs_tune"], cfg["lr"])
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_model = model  # keep the model (already trained on tuning split)

    # Retrain on full data with best config
    rng = np.random.default_rng(SEED)
    model = MLP(vocab_size, context_len, best_cfg["emb_dim"], best_cfg["hidden"], num_classes, rng)
    train_model(model, X, y, X, y, best_cfg["epochs_full"], best_cfg["lr"])  # no validation needed
    save_weights(model, sys.argv[4])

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 36) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x4D4C5031) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t vocab_size = hd[2], context_len = hd[3], emb_dim = hd[4], num_hidden = hd[5];
    uint32_t hidden1 = hd[6], hidden2 = hd[7], num_classes = hd[8];
    if (vocab_size != 256 || context_len != 16 || num_classes != 65 || num_hidden != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected = 36;
    expected += vocab_size * emb_dim * 4;
    expected += (context_len * emb_dim) * hidden1 * 4;
    expected += hidden1 * 4;
    expected += hidden1 * hidden2 * 4;
    expected += hidden2 * 4;
    expected += hidden2 * num_classes * 4;
    expected += num_classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *emb = (const float*)(wb + 36);
    const float *W1 = emb + vocab_size * emb_dim;
    const float *b1 = W1 + (context_len * emb_dim) * hidden1;
    const float *W2 = b1 + hidden1;
    const float *b2 = W2 + hidden1 * hidden2;
    const float *Wout = b2 + hidden2;
    const float *bout = Wout + hidden2 * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h1 = malloc(hidden1 * sizeof(float));
    float *h2 = malloc(hidden2 * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));
    float *flat = malloc(context_len * emb_dim * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, context_len); return 3; }

        // Embedding lookup and flatten
        for (int j = 0; j < context_len; j++) {
            const float *e = emb + xi[j] * emb_dim;
            memcpy(flat + j * emb_dim, e, emb_dim * sizeof(float));
        }

        // Layer 1: Linear + ReLU
        for (int u = 0; u < hidden1; u++) {
            float sum = b1[u];
            for (int v = 0; v < context_len * emb_dim; v++) sum += flat[v] * W1[v * hidden1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }

        // Layer 2: Linear + ReLU
        for (int u = 0; u < hidden2; u++) {
            float sum = b2[u];
            for (int v = 0; v < hidden1; v++) sum += h1[v] * W2[v * hidden2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }

        // Output layer
        for (int c = 0; c < num_classes; c++) {
            float sum = bout[c];
            for (int v = 0; v < hidden2; v++) sum += h2[v] * Wout[v * num_classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```