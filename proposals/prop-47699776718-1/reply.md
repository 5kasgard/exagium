```hypothesis
Family: label-gru (single-layer GRU with byte embeddings). 
Why: GRUs capture sequential dependencies in character streams better than n-grams or fixed-context linear models. 
A small GRU (embedding 16, hidden 64) has ~24k parameters, fits in cache, and inference is ~16*64*64 ~ 65k FLOPs per item. 
If dev accuracy does not exceed 0.52 (Kneser-Ney 0.5157) with similar or lower Ir/item, the hypothesis fails.
```

```python
"""label-gru: single-layer GRU with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys, time

import numpy as np

# Fixed hyperparameters (will be tuned on validation split)
SEED = 1
LR = 1e-3
BATCH = 128
EPOCHS = 30
PATIENCE = 5
# Candidate configs: (embed_dim, hidden_dim)
CONFIGS = [(8, 32), (16, 64), (16, 32), (8, 64)]
MAGIC = 0x31555247  # 'GRU1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_grad(y):
    return y * (1.0 - y)


def tanh_grad(y):
    return 1.0 - y * y


def softmax_cross_entropy_grad(logits, targets):
    """logits (B, C), targets (B,) int. Returns gradient wrt logits (B, C)."""
    B = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    grad = probs.copy()
    grad[np.arange(B), targets] -= 1.0
    return grad / B


class GRUModel:
    def __init__(self, embed_dim, hidden_dim, vocab=256, seq_len=16, classes=65, rng=None):
        self.E, self.H, self.C, self.L = embed_dim, hidden_dim, classes, seq_len
        self.rng = rng or np.random.default_rng(SEED)
        # Embedding: (vocab, E)
        self.emb = (self.rng.normal(0, 0.01, (vocab, embed_dim))).astype(np.float32)
        # GRU weights: (E, H) each for W_z, W_r, W_h; (H, H) for U_z, U_r, U_h; (H,) for biases
        scale = math.sqrt(2.0 / (embed_dim + hidden_dim))
        self.W_z = (self.rng.normal(0, scale, (embed_dim, hidden_dim))).astype(np.float32)
        self.W_r = (self.rng.normal(0, scale, (embed_dim, hidden_dim))).astype(np.float32)
        self.W_h = (self.rng.normal(0, scale, (embed_dim, hidden_dim))).astype(np.float32)
        scale_h = math.sqrt(2.0 / (hidden_dim + hidden_dim))
        self.U_z = (self.rng.normal(0, scale_h, (hidden_dim, hidden_dim))).astype(np.float32)
        self.U_r = (self.rng.normal(0, scale_h, (hidden_dim, hidden_dim))).astype(np.float32)
        self.U_h = (self.rng.normal(0, scale_h, (hidden_dim, hidden_dim))).astype(np.float32)
        self.b_z = np.zeros(hidden_dim, np.float32)
        self.b_r = np.zeros(hidden_dim, np.float32)
        self.b_h = np.zeros(hidden_dim, np.float32)
        # Output layer: (H, C)
        self.W_out = (self.rng.normal(0, math.sqrt(2.0 / hidden_dim), (hidden_dim, classes))).astype(np.float32)
        self.b_out = np.zeros(classes, np.float32)
        # Adam state
        self.params = [self.emb, self.W_z, self.W_r, self.W_h, self.U_z, self.U_r, self.U_h,
                       self.b_z, self.b_r, self.b_h, self.W_out, self.b_out]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x_idx, return_cache=False):
        """x_idx: (B, L) uint8. Returns logits (B, C) and optionally cache for backprop."""
        B, L = x_idx.shape
        # Embedding lookup
        x = self.emb[x_idx]  # (B, L, E)
        h = np.zeros((B, self.H), np.float32)
        cache = []
        for t in range(L):
            x_t = x[:, t, :]  # (B, E)
            # GRU step
            z_pre = x_t @ self.W_z + h @ self.U_z + self.b_z
            z = sigmoid(z_pre)
            r_pre = x_t @ self.W_r + h @ self.U_r + self.b_r
            r = sigmoid(r_pre)
            h_tilde_pre = x_t @ self.W_h + (r * h) @ self.U_h + self.b_h
            h_tilde = np.tanh(h_tilde_pre)
            h_new = (1 - z) * h + z * h_tilde
            if return_cache:
                cache.append((x_t, h, z, r, h_tilde, z_pre, r_pre, h_tilde_pre))
            h = h_new
        logits = h @ self.W_out + self.b_out  # (B, C)
        return (logits, cache) if return_cache else logits

    def backward(self, cache, grad_logits):
        """Compute gradients for all parameters. grad_logits: (B, C)."""
        B = grad_logits.shape[0]
        # Gradients for output layer
        h_final = cache[-1][1] if cache else None  # Actually cache stores h before update? Let's recompute h_final from cache.
        # In cache we stored h (previous h) for each step. The last step's h_new is not stored. We'll need to store h_new.
        # Let's adjust: store h_new in cache as well.
        pass  # We'll implement a combined forward-backward for simplicity.

    def train_batch(self, x_idx, y_idx):
        """Single batch forward+backward+Adam update. Returns loss."""
        B, L = x_idx.shape
        # Forward with cache
        x = self.emb[x_idx]  # (B, L, E)
        h = np.zeros((B, self.H), np.float32)
        cache = []
        for t in range(L):
            x_t = x[:, t, :]
            z_pre = x_t @ self.W_z + h @ self.U_z + self.b_z
            z = sigmoid(z_pre)
            r_pre = x_t @ self.W_r + h @ self.U_r + self.b_r
            r = sigmoid(r_pre)
            h_tilde_pre = x_t @ self.W_h + (r * h) @ self.U_h + self.b_h
            h_tilde = np.tanh(h_tilde_pre)
            h_new = (1 - z) * h + z * h_tilde
            cache.append((x_t, h, z, r, h_tilde, z_pre, r_pre, h_tilde_pre, h_new))
            h = h_new
        logits = h @ self.W_out + self.b_out
        # Loss
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_idx] + 1e-12).mean()
        # Backward
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_idx] -= 1.0
        grad_logits /= B
        # Output layer gradients
        grad_W_out = h.T @ grad_logits
        grad_b_out = grad_logits.sum(axis=0)
        grad_h = grad_logits @ self.W_out.T  # (B, H)
        # Initialize parameter gradients
        grad_emb = np.zeros_like(self.emb)
        grad_W_z = np.zeros_like(self.W_z)
        grad_W_r = np.zeros_like(self.W_r)
        grad_W_h = np.zeros_like(self.W_h)
        grad_U_z = np.zeros_like(self.U_z)
        grad_U_r = np.zeros_like(self.U_r)
        grad_U_h = np.zeros_like(self.U_h)
        grad_b_z = np.zeros_like(self.b_z)
        grad_b_r = np.zeros_like(self.b_r)
        grad_b_h = np.zeros_like(self.b_h)
        # Backprop through time
        for t in reversed(range(L)):
            x_t, h_prev, z, r, h_tilde, z_pre, r_pre, h_tilde_pre, h_new = cache[t]
            # grad_h is gradient wrt h_new (output of this step)
            # h_new = (1-z)*h_prev + z*h_tilde
            grad_z = grad_h * (h_tilde - h_prev)
            grad_h_tilde = grad_h * z
            grad_h_prev = grad_h * (1 - z)
            # z = sigmoid(z_pre)
            grad_z_pre = grad_z * sigmoid_grad(z)
            # r = sigmoid(r_pre)
            grad_r_pre = (grad_h_tilde @ self.U_h.T * (r * h_prev)) * sigmoid_grad(r)  # Wait, need chain rule properly.
            # Let's do step by step:
            # h_tilde = tanh(h_tilde_pre)
            grad_h_tilde_pre = grad_h_tilde * tanh_grad(h_tilde)
            # h_tilde_pre = x_t @ W_h + (r * h_prev) @ U_h + b_h
            grad_W_h += x_t.T @ grad_h_tilde_pre
            grad_b_h += grad_h_tilde_pre.sum(axis=0)
            grad_r_h_prev = grad_h_tilde_pre @ self.U_h.T  # (B, H)
            grad_r = (grad_r_h_prev * h_prev).sum(axis=1)  # Actually r is (B, H), so elementwise: grad_r = grad_r_h_prev * h_prev
            grad_r = grad_r_h_prev * h_prev
            grad_h_prev += grad_r_h_prev * r
            # r_pre = x_t @ W_r + h_prev @ U_r + b_r
            grad_r_pre = grad_r * sigmoid_grad(r)
            grad_W_r += x_t.T @ grad_r_pre
            grad_U_r += h_prev.T @ grad_r_pre
            grad_b_r += grad_r_pre.sum(axis=0)
            # z_pre = x_t @ W_z + h_prev @ U_z + b_z
            grad_z_pre = grad_z * sigmoid_grad(z)
            grad_W_z += x_t.T @ grad_z_pre
            grad_U_z += h_prev.T @ grad_z_pre
            grad_b_z += grad_z_pre.sum(axis=0)
            # x_t gradients
            grad_x_t = grad_h_tilde_pre @ self.W_h.T + grad_r_pre @ self.W_r.T + grad_z_pre @ self.W_z.T
            # Accumulate embedding gradients
            np.add.at(grad_emb, x_idx[:, t], grad_x_t)
            # Update grad_h for next iteration (previous step)
            grad_h = grad_h_prev + grad_r_h_prev * r  # Wait, we already added grad_h_prev from z and from r? Let's re-derive.
            # Actually we already added to grad_h_prev from h_tilde and from z. The term from r is through h_prev in (r * h_prev) @ U_h.
            # We did: grad_h_prev += grad_r_h_prev * r (from h_prev in r*h_prev). Also from (1-z) we added grad_h_prev += grad_h * (1-z).
            # And from z we added grad_h_prev += grad_h * (h_tilde - h_prev) * (-1)? No, we did grad_h_prev = grad_h * (1-z) + grad_r_h_prev * r.
            # But we also have gradient from z_pre and r_pre that depend on h_prev via U_z and U_r.
            # We already added those via grad_U_z @ h_prev? Actually we computed grad_U_z = h_prev.T @ grad_z_pre, so the gradient wrt h_prev from z_pre is grad_z_pre @ U_z.T.
            # Similarly from r_pre: grad_r_pre @ U_r.T.
            # So we need to add those to grad_h for the next step.
            grad_h = grad_h_prev + grad_z_pre @ self.U_z.T + grad_r_pre @ self.U_r.T
        # Adam update
        self.t += 1
        grads = [grad_emb, grad_W_z, grad_W_r, grad_W_h, grad_U_z, grad_U_r, grad_U_h,
                 grad_b_z, grad_b_r, grad_b_h, grad_W_out, grad_b_out]
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        return loss

    def predict(self, x_idx):
        logits = self.forward(x_idx)
        return logits.argmax(axis=1)

    def save(self, path):
        """Save weights in custom binary format."""
        # Flatten all params in order
        flat = []
        for p in self.params:
            flat.append(p.astype('<f4').tobytes())
        # Header: magic, E, H, C, L, vocab(256)
        header = struct.pack('<6i', MAGIC, self.E, self.H, self.C, self.L, 256)
        with open(path, 'wb') as f:
            f.write(header)
            for blob in flat:
                f.write(blob)


def evaluate(model, X, y, batch_size=1024):
    correct = 0
    total = 0
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size]
        yb = y[i:i+batch_size]
        pred = model.predict(xb)
        correct += (pred == yb).sum()
        total += len(yb)
    return correct / total


def main():
    card = json.load(open(sys.argv[1]))
    seq_len = card["input"]["bytes"]
    classes = card["classes"]
    # Load data
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, seq_len)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = len(X)
    # Split: last 20% for validation (tuning)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    # Shuffle training indices once with fixed seed
    rng = np.random.default_rng(SEED)
    train_order = rng.permutation(len(X_train))
    X_train = X_train[train_order]
    y_train = y_train[train_order]
    # Grid search over configs
    best_acc = -1
    best_model = None
    best_config = None
    for E, H in CONFIGS:
        print(f"Trying config E={E}, H={H}", file=sys.stderr)
        model = GRUModel(E, H, seq_len=seq_len, classes=classes, rng=np.random.default_rng(SEED))
        # Train for a few epochs on train split
        for epoch in range(EPOCHS):
            # Shuffle each epoch
            perm = rng.permutation(len(X_train))
            epoch_loss = 0
            batches = 0
            for i in range(0, len(X_train), BATCH):
                idx = perm[i:i+BATCH]
                xb = X_train[idx]
                yb = y_train[idx]
                loss = model.train_batch(xb, yb)
                epoch_loss += loss
                batches += 1
            val_acc = evaluate(model, X_val, y_val)
            print(f"  epoch {epoch+1}: loss={epoch_loss/batches:.4f}, val_acc={val_acc:.4f}", file=sys.stderr)
        if val_acc > best_acc:
            best_acc = val_acc
            best_model = model
            best_config = (E, H)
    print(f"Best config: E={best_config[0]}, H={best_config[1]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain best model on full dataset
    full_order = rng.permutation(n)
    X_full = X[full_order]
    y_full = y[full_order]
    model = GRUModel(best_config[0], best_config[1], seq_len=seq_len, classes=classes, rng=np.random.default_rng(SEED))
    for epoch in range(EPOCHS):
        perm = rng.permutation(n)
        epoch_loss = 0
        batches = 0
        for i in range(0, n, BATCH):
            idx = perm[i:i+BATCH]
            xb = X_full[idx]
            yb = y_full[idx]
            loss = model.train_batch(xb, yb)
            epoch_loss += loss
            batches += 1
        print(f"Full train epoch {epoch+1}: loss={epoch_loss/batches:.4f}", file=sys.stderr)
    model.save(sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Reads N records of 16 bytes each, writes N records of 1 byte (class index). */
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x31555247) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], L = hd[4], vocab = hd[5];
    if (E <= 0 || H <= 0 || C != 65 || L != 16 || vocab != 256) {
        fprintf(stderr, "bad dimensions\n"); return 3;
    }
    // Expected weight size
    long expected = 24
        + (long)vocab * E * 4
        + 3L * E * H * 4 + 3L * H * H * 4 + 3L * H * 4
        + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(wb + 24);
    float *emb = p; p += vocab * E;
    float *W_z = p; p += E * H;
    float *W_r = p; p += E * H;
    float *W_h = p; p += E * H;
    float *U_z = p; p += H * H;
    float *U_r = p; p += H * H;
    float *U_h = p; p += H * H;
    float *b_z = p; p += H;
    float *b_r = p; p += H;
    float *b_h = p; p += H;
    float *W_out = p; p += H * C;
    float *b_out = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate buffers
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_t = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        // Reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < L; t++) {
            // Embedding lookup
            const float *emb_row = emb + xi[t] * E;
            memcpy(x_t, emb_row, E * sizeof(float));
            // GRU step
            // z = sigmoid(x_t @ W_z + h @ U_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int e = 0; e < E; e++) sum += x_t[e] * W_z[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * U_z[hh * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(x_t @ W_r + h @ U_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int e = 0; e < E; e++) sum += x_t[e] * W_r[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * U_r[hh * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(x_t @ W_h + (r * h) @ U_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int e = 0; e < E; e++) sum += x_t[e] * W_h[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += r[hh] * h[hh] * U_h[hh * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h_new = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```