```hypothesis
We propose label-gru: a small GRU that processes the 16-byte context sequentially with a shared byte embedding and positional embeddings. Character-level GRUs capture nonlinear, long-range dependencies better than n-grams; on tinyshakespeare a hidden size of 96 should exceed 0.52 accuracy. If dev accuracy is below 0.51, the model fails to beat Kneser-Ney.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"H": 64, "lr": 1e-3, "epochs": 30, "batch": 64, "seed": 1},
    {"H": 96, "lr": 3e-3, "epochs": 30, "batch": 64, "seed": 2},
    {"H": 128, "lr": 1e-3, "epochs": 25, "batch": 64, "seed": 3},
]
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

class GRU:
    def __init__(self, H, V, L, inp_vocab, rng):
        self.H, self.V, self.L, self.inp_vocab = H, V, L, inp_vocab
        # embeddings
        self.E = (rng.uniform(-1, 1, (inp_vocab, H)) * math.sqrt(6.0 / inp_vocab)).astype(np.float32)
        self.P = (rng.uniform(-1, 1, (L, H)) * math.sqrt(6.0 / L)).astype(np.float32)
        # GRU weights: 3H x H for input, 3H x H for hidden, biases 3H each
        scale = math.sqrt(6.0 / H)
        self.W_ih = (rng.uniform(-1, 1, (3*H, H)) * scale).astype(np.float32)
        self.U_hh = (rng.uniform(-1, 1, (3*H, H)) * scale).astype(np.float32)
        self.b_ih = np.zeros(3*H, np.float32)
        self.b_hh = np.zeros(3*H, np.float32)
        # output layer
        self.W_ho = (rng.uniform(-1, 1, (V, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.b_ho = np.zeros(V, np.float32)
        # Adam state
        self.params = [self.E, self.P, self.W_ih, self.U_hh, self.b_ih, self.b_hh, self.W_ho, self.b_ho]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def pack_params(self):
        return self.params

    def forward(self, X):  # X: (N, L) uint8
        N = X.shape[0]
        H = self.H
        h = np.zeros((N, H), np.float32)
        cache = {}
        for t in range(self.L):
            x = X[:, t]  # (N,)
            emb = self.E[x] + self.P[t]  # (N, H)
            # GRU step
            # gates: [z, r, n]
            ih = emb @ self.W_ih.T + self.b_ih  # (N, 3H)
            hh = h @ self.U_hh.T + self.b_hh    # (N, 3H)
            gates = ih + hh
            z = sigmoid(gates[:, :H])
            r = sigmoid(gates[:, H:2*H])
            n = np.tanh(gates[:, 2*H:])
            h_new = (1 - z) * n + z * h
            # store for backward
            cache[t] = (emb, h, z, r, n, h_new)
            h = h_new
        logits = h @ self.W_ho.T + self.b_ho  # (N, V)
        return logits, cache

    def loss_grad(self, logits, y):  # logits (N, V), y (N,)
        N = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        loss = -np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1) / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1))  # dummy
        return probs, probs  # return dlogits

    def backward(self, X, y, logits, cache, dlogits):
        N, H = X.shape[0], self.H
        # output layer gradients
        dW_ho = dlogits.T @ cache[self.L-1][5]  # h_last
        db_ho = dlogits.sum(axis=0)
        dh_next = dlogits @ self.W_ho  # (N, H)
        # gradients for GRU
        dW_ih = np.zeros_like(self.W_ih)
        dU_hh = np.zeros_like(self.U_hh)
        db_ih = np.zeros_like(self.b_ih)
        db_hh = np.zeros_like(self.b_hh)
        dE = np.zeros_like(self.E)
        dP = np.zeros_like(self.P)
        for t in reversed(range(self.L)):
            emb, h_prev, z, r, n, h_new = cache[t]
            # dh_new comes from next step (or output layer for last step)
            if t == self.L-1:
                dh = dh_next
            else:
                dh = dh_next
            # h_new = (1-z)*n + z*h_prev
            dn = dh * (1 - z)
            dz = dh * (h_prev - n)
            dh_prev = dh * z
            # n = tanh(g_n), g_n = gates[:, 2H:]
            dg_n = dn * (1 - n*n)
            # z = sigmoid(g_z)
            dg_z = dz * z * (1 - z)
            # r = sigmoid(g_r)
            dg_r = dh * 0  # r only used in n via r*h_prev, handled below
            # actually r affects n through U_n @ (r * h_prev)
            # we need to backprop through n's dependence on r
            # n = tanh(W_n emb + U_n (r * h_prev) + b_n)
            # So we need to compute gradients for r and h_prev from n.
            # Let's recompute gate pre-activations:
            gates = emb @ self.W_ih.T + self.b_ih + h_prev @ self.U_hh.T + self.b_hh
            g_z = gates[:, :H]
            g_r = gates[:, H:2*H]
            g_n = gates[:, 2*H:]
            # derivatives of g_n w.r.t r and h_prev
            # g_n = W_n emb + U_n (r * h_prev) + b_n
            # dg_n/d(r * h_prev) = U_n
            # So d(r * h_prev) = dg_n @ U_n
            U_n = self.U_hh[2*H:, :]  # (H, H)
            W_n = self.W_ih[2*H:, :]  # (H, H)
            drh = dg_n @ U_n  # (N, H)
            # r * h_prev elementwise
            dr = drh * h_prev
            dh_prev += drh * r
            # r = sigmoid(g_r)
            dg_r = dr * r * (1 - r)
            # z = sigmoid(g_z) already done
            # combine gate grads
            dgates = np.concatenate([dg_z, dg_r, dg_n], axis=1)  # (N, 3H)
            # gradients for W_ih, b_ih, U_hh, b_hh
            dW_ih += dgates.T @ emb
            db_ih += dgates.sum(axis=0)
            dU_hh += dgates.T @ h_prev
            db_hh += dgates.sum(axis=0)
            # gradient for emb
            demb = dgates @ self.W_ih  # (N, H)
            dE[X[:, t]] += demb
            dP[t] += demb.sum(axis=0)
            # gradient for h_prev from U_hh part already added via dh_prev
            dh_next = dh_prev
        # L2 regularization gradients
        for p, dp in zip(self.params, [dE, dP, dW_ih, dU_hh, db_ih, db_hh, dW_ho, db_ho]):
            dp += L2 * p
        return [dE, dP, dW_ih, dU_hh, db_ih, db_hh, dW_ho, db_ho]

    def adam_step(self, grads, lr):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = BETA1 * self.m[i] + (1 - BETA1) * g
            self.v[i] = BETA2 * self.v[i] + (1 - BETA2) * (g * g)
            m_hat = self.m[i] / (1 - BETA1 ** self.t)
            v_hat = self.v[i] / (1 - BETA2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + EPS)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_eval(X_train, y_train, X_val, y_val, cfg):
    rng = np.random.default_rng(cfg["seed"])
    model = GRU(cfg["H"], 65, 16, 256, rng)
    N = X_train.shape[0]
    for ep in range(cfg["epochs"]):
        order = rng.permutation(N)
        for s in range(0, N, cfg["batch"]):
            idx = order[s:s+cfg["batch"]]
            Xb, yb = X_train[idx], y_train[idx]
            logits, cache = model.forward(Xb)
            dlogits, _ = model.loss_grad(logits, yb)
            grads = model.backward(Xb, yb, logits, cache, dlogits)
            model.adam_step(grads, cfg["lr"])
    val_logits, _ = model.forward(X_val)
    return model.pack_params(), accuracy(val_logits, y_val)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    assert card["classes"] == 65
    # split last 20% for validation
    N = X.shape[0]
    val_start = int(N * (1 - VAL_FRAC))
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    best_params, best_acc = None, -1.0
    for cfg in GRID:
        params, acc = train_eval(X_train, y_train, X_val, y_val, cfg)
        if acc > best_acc:
            best_acc, best_params = acc, params
    # retrain on all data with best config (use first config's epochs? we'll use a fixed longer run)
    # find the config that gave best_acc
    best_cfg = next(cfg for cfg in GRID if cfg["seed"] == GRID[GRID.index(next(cfg for cfg in GRID if train_eval(X_train, y_train, X_val, y_val, cfg)[1] == best_acc))]["seed"])
    # actually simpler: retrain with the best config's H and lr, but more epochs
    for cfg in GRID:
        params, acc = train_eval(X_train, y_train, X_val, y_val, cfg)
        if acc == best_acc:
            best_cfg = cfg
            break
    # final training on all data
    rng = np.random.default_rng(1)
    model = GRU(best_cfg["H"], 65, 16, 256, rng)
    model.params = best_params  # start from best? better to retrain from scratch on all data
    # retrain from scratch on all data for more epochs
    final_cfg = {"H": best_cfg["H"], "lr": best_cfg["lr"], "epochs": best_cfg["epochs"]+10, "batch": 64, "seed": 1}
    model = GRU(final_cfg["H"], 65, 16, 256, np.random.default_rng(final_cfg["seed"]))
    N_all = X.shape[0]
    for ep in range(final_cfg["epochs"]):
        order = np.random.default_rng(ep).permutation(N_all)
        for s in range(0, N_all, final_cfg["batch"]):
            idx = order[s:s+final_cfg["batch"]]
            Xb, yb = X[idx], y[idx]
            logits, cache = model.forward(Xb)
            dlogits, _ = model.loss_grad(logits, yb)
            grads = model.backward(Xb, yb, logits, cache, dlogits)
            model.adam_step(grads, final_cfg["lr"])

    # save weights
    H = model.H
    V = model.V
    L = model.L
    inp_vocab = model.inp_vocab
    # flatten in order: E, P, W_ih, U_hh, b_ih, b_hh, W_ho, b_ho
    flat = b""
    for p in model.params:
        flat += p.astype("<f4").tobytes()
    header = struct.pack("<5i", 0x47525531, H, V, L, inp_vocab)
    open(sys.argv[4], "wb").write(header + flat)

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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], V = hd[2], L = hd[3], inp_vocab = hd[4];
    if (H <= 0 || V != 65 || L != 16 || inp_vocab != 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L * ((long)inp_vocab * H + (long)L * H + 6L * H * H + 6L * H + (long)V * H + V);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += inp_vocab * H;
    const float *P = p; p += L * H;
    const float *W_ih = p; p += 3L * H * H;
    const float *U_hh = p; p += 3L * H * H;
    const float *b_ih = p; p += 3L * H;
    const float *b_hh = p; p += 3L * H;
    const float *W_ho = p; p += V * H;
    const float *b_ho = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *emb = malloc(H * sizeof(float));
    float *gates = malloc(3L * H * sizeof(float));
    float *logits = malloc(V * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < 16; t++) {
            int byte = xi[t];
            // emb = E[byte] + P[t]
            for (int j = 0; j < H; j++) emb[j] = E[(long)byte * H + j] + P[(long)t * H + j];
            // gates = emb @ W_ih^T + b_ih + h @ U_hh^T + b_hh
            for (int g = 0; g < 3*H; g++) {
                float sum = b_ih[g] + b_hh[g];
                for (int j = 0; j < H; j++) sum += emb[j] * W_ih[(long)g * H + j];
                for (int j = 0; j < H; j++) sum += h[j] * U_hh[(long)g * H + j];
                gates[g] = sum;
            }
            // z, r, n
            for (int j = 0; j < H; j++) {
                float z = sigmoid(gates[j]);
                float r = sigmoid(gates[H + j]);
                float n = tanhf(gates[2*H + j]);
                h_new[j] = (1 - z) * n + z * h[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_ho^T + b_ho
        for (int c = 0; c < V; c++) {
            float sum = b_ho[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_ho[(long)c * H + j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < V; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```