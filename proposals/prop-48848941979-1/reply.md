```hypothesis
Propose label-gru: a tiny GRU that reads the 16-byte context sequentially. 
Character-level language modeling benefits from sequential state; GRU gates capture variable-length dependencies better than fixed-window MLPs or n-grams. 
With embedding size 32 and hidden size 64 (~31k params) it should surpass Kneser-Ney's 0.5157 dev accuracy while running at ~10k Ir/item. 
If dev accuracy stays below 0.50 the hypothesis fails.
```

```python
"""label-gru: GRU with byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on tuning split, then trained on all data)
EMB_DIM = 32
HIDDEN = 64
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS_TUNE = 5
EPOCHS_FULL = 20
SAMPLES_PER_EPOCH = 600000  # for epoch count ceiling

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

class GRU:
    def __init__(self, rng, V, E, H, C):
        self.V, self.E, self.H, self.C = V, E, H, C
        # embeddings
        self.emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / (V + E))).astype(np.float32)
        # GRU weights: reset, update, new gates
        self.W_xr = (rng.uniform(-1, 1, (H, E)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        self.W_xz = (rng.uniform(-1, 1, (H, E)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        self.W_xn = (rng.uniform(-1, 1, (H, E)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        self.W_hr = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (2 * H))).astype(np.float32)
        self.W_hz = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (2 * H))).astype(np.float32)
        self.W_hn = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (2 * H))).astype(np.float32)
        self.b_r = np.zeros(H, np.float32)
        self.b_z = np.zeros(H, np.float32)
        self.b_n = np.zeros(H, np.float32)
        # output
        self.W_out = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
        self.b_out = np.zeros(C, np.float32)

    def pack_params(self):
        return [self.emb, self.W_xr, self.W_xz, self.W_xn,
                self.W_hr, self.W_hz, self.W_hn,
                self.b_r, self.b_z, self.b_n,
                self.W_out, self.b_out]

    def forward(self, X, store=False):
        """X: (B, 16) uint8. Returns logits (B, C) and optionally cache."""
        B = X.shape[0]
        h = np.zeros((B, self.H), np.float32)
        if store:
            cache = {'h': [h.copy()], 'r': [], 'z': [], 'n': [], 'n_pre': [], 'x_emb': []}
        for t in range(16):
            x_t = self.emb[X[:, t]]          # (B, E)
            # gates
            r_pre = x_t @ self.W_xr.T + h @ self.W_hr.T + self.b_r
            r = sigmoid(r_pre)
            z_pre = x_t @ self.W_xz.T + h @ self.W_hz.T + self.b_z
            z = sigmoid(z_pre)
            n_pre = x_t @ self.W_xn.T + (r * h) @ self.W_hn.T + self.b_n
            n = np.tanh(n_pre)
            h = (1 - z) * n + z * h
            if store:
                cache['x_emb'].append(x_t)
                cache['r'].append(r)
                cache['z'].append(z)
                cache['n'].append(n)
                cache['n_pre'].append(n_pre)
                cache['h'].append(h.copy())
        logits = h @ self.W_out.T + self.b_out
        if store:
            return logits, cache
        return logits

    def loss_grad(self, logits, y):
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        probs /= B
        loss = -np.log(np.exp(logits[np.arange(B), y] - logits.max(axis=1)) / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)).mean()
        return loss, probs.astype(np.float32)

    def backward(self, cache, grad_logits, y, B):
        # grad_logits: (B, C) = dL/dlogits
        # Output layer grads
        grad_W_out = grad_logits.T @ cache['h'][-1]          # (C, H)
        grad_b_out = grad_logits.sum(axis=0)                 # (C,)
        grad_h = grad_logits @ self.W_out                    # (B, H)

        # GRU grads accumulators
        grads = {k: np.zeros_like(v) for k, v in [
            ('W_xr', self.W_xr), ('W_xz', self.W_xz), ('W_xn', self.W_xn),
            ('W_hr', self.W_hr), ('W_hz', self.W_hz), ('W_hn', self.W_hn),
            ('b_r', self.b_r), ('b_z', self.b_z), ('b_n', self.b_n),
            ('emb', self.emb)
        ]}

        for t in reversed(range(16)):
            h_prev = cache['h'][t]
            x_t = cache['x_emb'][t]
            r = cache['r'][t]
            z = cache['z'][t]
            n = cache['n'][t]
            n_pre = cache['n_pre'][t]

            # dh from next step (or output at last step)
            dh = grad_h

            # h = (1-z)*n + z*h_prev
            grad_n = dh * (1 - z)
            grad_z = dh * (n - h_prev)
            grad_h_prev = dh * z

            # n = tanh(n_pre)
            grad_n_pre = grad_n * dtanh(n)
            # n_pre = x_t @ W_xn.T + (r * h_prev) @ W_hn.T + b_n
            grads['W_xn'] += x_t.T @ grad_n_pre
            grads['b_n'] += grad_n_pre.sum(axis=0)
            grad_r_h = grad_n_pre @ self.W_hn          # (B, H)  dL/d(r*h_prev)
            grads['W_hn'] += (r * h_prev).T @ grad_n_pre
            grad_r = grad_r_h * h_prev                  # (B, H)
            grad_h_prev += grad_r_h * r

            # r = sigmoid(r_pre)
            grad_r_pre = grad_r * dsigmoid(r)
            grads['W_xr'] += x_t.T @ grad_r_pre
            grads['W_hr'] += h_prev.T @ grad_r_pre
            grads['b_r'] += grad_r_pre.sum(axis=0)
            grad_h_prev += grad_r_pre @ self.W_hr
            grad_x = grad_r_pre @ self.W_xr

            # z = sigmoid(z_pre)
            grad_z_pre = grad_z * dsigmoid(z)
            grads['W_xz'] += x_t.T @ grad_z_pre
            grads['W_hz'] += h_prev.T @ grad_z_pre
            grads['b_z'] += grad_z_pre.sum(axis=0)
            grad_h_prev += grad_z_pre @ self.W_hz
            grad_x += grad_z_pre @ self.W_xz

            # x_t gradients
            grad_x += grad_n_pre @ self.W_xn
            # embedding gradients
            np.add.at(grads['emb'], X[:, t], grad_x)

            grad_h = grad_h_prev

        return grads

def evaluate(model, X, y):
    logits = model.forward(X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(model, X_tr, y_tr, X_val, y_val, epochs, rng):
    n = X_tr.shape[0]
    params = model.pack_params()
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = model.forward(Xb, store=True)
            loss, grad_logits = model.loss_grad(logits, yb)
            grads_dict = model.backward(cache, grad_logits, yb, len(yb))
            # map grads_dict to param order
            grad_list = [grads_dict['emb'], grads_dict['W_xr'], grads_dict['W_xz'], grads_dict['W_xn'],
                         grads_dict['W_hr'], grads_dict['W_hz'], grads_dict['W_hn'],
                         grads_dict['b_r'], grads_dict['b_z'], grads_dict['b_n'],
                         grad_logits.T @ cache['h'][-1], grad_logits.sum(axis=0)]
            # L2
            for p, g in zip(params, grad_list):
                g += L2 * p
            t += 1
            for i, (p, g) in enumerate(zip(params, grad_list)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    if best_params is not None:
        for p, bp in zip(params, best_params):
            p[:] = bp
    return best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = 256
    d = card["input"]["bytes"]
    assert d == 16

    rng = np.random.default_rng(SEED)
    # split last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Grid search on tuning split (small)
    best_cfg = None
    best_val = -1.0
    for E in [32]:
        for H in [64]:
            for lr in [1e-3]:
                for l2 in [1e-5]:
                    global LR, L2, EMB_DIM, HIDDEN
                    LR, L2, EMB_DIM, HIDDEN = lr, l2, E, H
                    model = GRU(rng, V, E, H, C)
                    val = train_model(model, X_tr, y_tr, X_val, y_val, EPOCHS_TUNE, rng)
                    if val > best_val:
                        best_val = val
                        best_cfg = (E, H, lr, l2)
    print(f"Best tuning config: {best_cfg}, val_acc={best_val:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    E, H, lr, l2 = best_cfg
    LR, L2, EMB_DIM, HIDDEN = lr, l2, E, H
    model = GRU(rng, V, E, H, C)
    train_model(model, X, y, X_val, y_val, EPOCHS_FULL, rng)  # validation not used but kept for early stop if desired

    # Export weights
    # Magic: 0x47525531 ('GRU1')
    # int32: d, E, H, C
    # float32: emb[V*E], W_xr[H*E], W_xz[H*E], W_xn[H*E],
    #          W_hr[H*H], W_hz[H*H], W_hn[H*H],
    #          b_r[H], b_z[H], b_n[H],
    #          W_out[C*H], b_out[C]
    out = struct.pack("<4i", 0x47525531, d, E, H, C)
    for arr in [model.emb, model.W_xr, model.W_xz, model.W_xn,
                model.W_hr, model.W_hz, model.W_hn,
                model.b_r, model.b_z, model.b_n,
                model.W_out, model.b_out]:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *emb = p; p += 256 * E;
    float *W_xr = p; p += H * E;
    float *W_xz = p; p += H * E;
    float *W_xn = p; p += H * E;
    float *W_hr = p; p += H * H;
    float *W_hz = p; p += H * H;
    float *W_hn = p; p += H * H;
    float *b_r = p; p += H;
    float *b_z = p; p += H;
    float *b_n = p; p += H;
    float *W_out = p; p += C * H;
    float *b_out = p; p += C;

    size_t expected = 20 + (size_t)(256*E + 3*H*E + 3*H*H + 3*H + C*H + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n_gate = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < 16; t++) {
            unsigned char byte = xi[t];
            float *e = emb + byte * E;
            // x_emb = e
            memcpy(x_emb, e, E * sizeof(float));
            // r = sigmoid(x_emb @ W_xr.T + h @ W_hr.T + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xr[j*E + k2];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hr[j*H + k2];
                r[j] = sigmoid(sum);
            }
            // z = sigmoid(x_emb @ W_xz.T + h @ W_hz.T + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xz[j*E + k2];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hz[j*H + k2];
                z[j] = sigmoid(sum);
            }
            // n = tanh(x_emb @ W_xn.T + (r * h) @ W_hn.T + b_n)
            for (int j = 0; j < H; j++) {
                float sum = b_n[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xn[j*E + k2];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * W_hn[j*H + k2];
                n_gate[j] = tanh_f(sum);
            }
            // h = (1 - z) * n + z * h
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * n_gate[j] + z[j] * h[j];
            }
        }
        // logits = h @ W_out.T + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[c*H + j];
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