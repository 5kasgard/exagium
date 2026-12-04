```hypothesis
Family: label-gru (GRU over byte embeddings). The 16-byte context is a short character sequence; a tiny GRU (E=32, H=64) captures sequential dependencies better than fixed-window tables or n-grams. It should exceed label-kn's 0.5157 accuracy while staying fast (≈20k params, 16 steps/item). Failure: dev accuracy ≤0.5157 or inference >2× label-linear ns/item.
```

```python
"""label-gru: GRU over byte embeddings for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train.in."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"E": 16, "H": 32, "lr": 0.01, "epochs_tune": 5, "epochs_full": 20},
    {"E": 32, "H": 64, "lr": 0.001, "epochs_tune": 5, "epochs_full": 20},
]
SEED = 1
BATCH = 64
L2 = 1e-4
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class GRU:
    def __init__(self, E, H, C, rng):
        self.E, self.H, self.C = E, H, C
        # Embedding: 256 x E
        self.emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
        # GRU weights: concat [x; h] -> (E+H) x 3H
        fan_in = E + H
        self.W = (rng.uniform(-1, 1, (fan_in, 3 * H)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        self.b = np.zeros(3 * H, np.float32)
        # Output: H -> C
        self.W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.b_out = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.emb, self.W, self.b, self.W_out, self.b_out]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):  # X: (N, 16) uint8
        N, T = X.shape
        H = self.H
        h = np.zeros((N, H), np.float32)
        # Cache for backward
        cache = {"x": [], "h_prev": [], "z": [], "r": [], "h_tilde": [], "h": [], "concat": []}
        for t in range(T):
            x_emb = self.emb[X[:, t]]  # (N, E)
            concat = np.concatenate([x_emb, h], axis=1)  # (N, E+H)
            gates = concat @ self.W + self.b  # (N, 3H)
            z = 1.0 / (1.0 + np.exp(-gates[:, :H]))
            r = 1.0 / (1.0 + np.exp(-gates[:, H:2*H]))
            h_tilde = np.tanh(np.concatenate([x_emb, r * h], axis=1) @ self.W[:, 2*H:] + self.b[2*H:])
            h = (1 - z) * h + z * h_tilde
            cache["x"].append(x_emb)
            cache["h_prev"].append(h.copy())
            cache["z"].append(z)
            cache["r"].append(r)
            cache["h_tilde"].append(h_tilde)
            cache["h"].append(h.copy())
            cache["concat"].append(concat)
        logits = h @ self.W_out + self.b_out  # (N, C)
        return logits, cache

    def loss_grad(self, logits, y, cache):
        N = logits.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        # Output layer grads
        h_last = cache["h"][-1]
        gW_out = h_last.T @ probs
        gb_out = probs.sum(axis=0)
        # Backprop through time
        dh_next = probs @ self.W_out.T
        gW = np.zeros_like(self.W)
        gb = np.zeros_like(self.b)
        gemb = np.zeros_like(self.emb)
        for t in reversed(range(16)):
            h_prev = cache["h_prev"][t]
            z = cache["z"][t]
            r = cache["r"][t]
            h_tilde = cache["h_tilde"][t]
            concat = cache["concat"][t]
            x_emb = cache["x"][t]
            # dh = dh_next + (1-z)*dh_next? Wait, h = (1-z)*h_prev + z*h_tilde
            # dh_prev = (1-z)*dh
            # dh_tilde = z*dh
            # dz = (h_tilde - h_prev)*dh
            # dr = (h_prev * (1 - h_tilde^2)) * dh_tilde? Actually h_tilde = tanh(W_h [x; r*h_prev] + b_h)
            # Let's compute gradients step by step
            dh = dh_next
            dh_tilde = z * dh
            dz = (h_tilde - h_prev) * dh
            # h_tilde = tanh(u), u = [x; r*h_prev] @ W_h + b_h
            dtanh = (1 - h_tilde**2) * dh_tilde
            # Split dtanh into dx_emb and d(r*h_prev)
            # W_h is last H columns of self.W
            W_h = self.W[:, 2*self.H:]
            d_concat_h = dtanh @ W_h.T
            dx_emb_h = d_concat_h[:, :self.E]
            d_rh = d_concat_h[:, self.E:]
            # r*h_prev gradient
            dr = h_prev * d_rh
            dh_prev_r = r * d_rh
            # z and r gates gradients
            dz_sig = dz * z * (1 - z)
            dr_sig = dr * r * (1 - r)
            # Concatenated gate gradients
            dgates = np.concatenate([dz_sig, dr_sig, dtanh], axis=1)
            gW += concat.T @ dgates
            gb += dgates.sum(axis=0)
            # Gradient to concat input [x_emb; h_prev]
            dconcat = dgates @ self.W.T
            dx_emb_g = dconcat[:, :self.E]
            dh_prev_g = dconcat[:, self.E:]
            # Total gradient to x_emb
            dx_emb = dx_emb_h + dx_emb_g
            # Accumulate embedding gradients
            np.add.at(gemb, X[:, t], dx_emb)
            # Gradient to h_prev
            dh_next = (1 - z) * dh + dh_prev_r + dh_prev_g
        # Add L2 regularization gradients
        for p, gp in zip(self.params, [gemb, gW, gb, gW_out, gb_out]):
            gp += L2 * p
        return [gemb, gW, gb, gW_out, gb_out]

    def adam_step(self, grads, lr):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            # Clip
            g = np.clip(g, -CLIP, CLIP)
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, X):
        logits, _ = self.forward(X)
        return logits.argmax(axis=1)

    def pack(self):
        # Flatten all params in fixed order
        return np.concatenate([p.ravel() for p in self.params])

    @staticmethod
    def expected_size(E, H, C):
        return 256*E + (E+H)*3*H + 3*H + H*C + C

def evaluate(model, X, y):
    pred = model.predict(X)
    return (pred == y).mean()

def train_split(model, X, y, epochs, rng):
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            logits, cache = model.forward(X[idx])
            grads = model.loss_grad(logits, y[idx], cache)
            model.adam_step(grads, model.lr)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    # Tuning split is last 20% in file order
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_model = -1, None, None
    for cfg in GRID:
        m = GRU(cfg["E"], cfg["H"], C, rng)
        m.lr = cfg["lr"]
        train_split(m, X_train, y_train, cfg["epochs_tune"], rng)
        acc = evaluate(m, X_tune, y_tune)
        if acc > best_acc:
            best_acc, best_cfg, best_model = acc, cfg, m

    # Retrain on full data
    m = GRU(best_cfg["E"], best_cfg["H"], C, rng)
    m.lr = best_cfg["lr"]
    train_split(m, X, y, best_cfg["epochs_full"], rng)

    # Write weights.bin
    # Format: magic, d, E, H, C, then flat params (float32 little-endian)
    flat = m.pack().astype("<f4")
    header = struct.pack("<5i", 0x47525531, d, best_cfg["E"], best_cfg["H"], C)
    open(sys.argv[4], "wb").write(header + flat.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x47525531, d, E, H, C; then float32 arrays:
 *   emb[256*E], W[(E+H)*3H], b[3H], W_out[H*C], b_out[C] */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4 * (256*E + (E+H)*3*H + 3*H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W = emb + 256 * E;
    const float *b = W + (E + H) * 3 * H;
    const float *W_out = b + 3 * H;
    const float *b_out = W_out + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E + H) * sizeof(float));
    float *gates = malloc(3 * H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *x_emb = emb + xi[t] * E;
            memcpy(concat, x_emb, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            // gates = concat @ W + b
            for (int j = 0; j < 3 * H; j++) {
                float sum = b[j];
                for (int k2 = 0; k2 < E + H; k2++) sum += concat[k2] * W[k2 * 3 * H + j];
                gates[j] = sum;
            }
            float *z = gates, *r = gates + H, *h_tilde_in = gates + 2 * H;
            for (int j = 0; j < H; j++) {
                z[j] = sigmoid(z[j]);
                r[j] = sigmoid(r[j]);
            }
            // h_tilde = tanh( [x_emb; r*h] @ W_h + b_h )
            for (int j = 0; j < H; j++) {
                float sum = h_tilde_in[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W[(E + H) * 3 * H - H * H + k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * W[(E + H) * 3 * H - H * H + (E + k2) * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```