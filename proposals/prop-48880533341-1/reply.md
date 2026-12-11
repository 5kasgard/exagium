```hypothesis
A simple recurrent neural network (label-rnn) with an embedding layer, a single tanh RNN cell, and a linear output layer. The 16-byte context is processed sequentially, capturing order-sensitive patterns that n-grams and feedforward nets miss. With a small hidden size (64) and embedding (32), it stays fast. If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline), the hypothesis fails.
```

```python
"""label-rnn: character-level RNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: embedding (65->E) -> RNN tanh (E->H) -> linear (H->65).
Trains with Adam, cross-entropy, L2=1e-4, minibatch 64.
Tunes H,E,lr on last 20% of train.in, then retrains on all data.
Weights format (little-endian):
  magic 0x524E4E31, d=16, C=65, H, E
  W_emb[65*E], W_xh[E*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C] (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
L2 = 1e-4
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    sums = exp.sum(axis=1, keepdims=True)
    probs = exp / sums
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.astype(np.float32)
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

class RNN:
    def __init__(self, H, E, C, V, rng):
        self.H, self.E, self.C, self.V = H, E, C, V
        scale = lambda n: math.sqrt(6.0 / n)
        self.W_emb = (rng.uniform(-1,1,(V,E)) * scale(V+E)).astype(np.float32)
        self.W_xh  = (rng.uniform(-1,1,(E,H)) * scale(E+H)).astype(np.float32)
        self.W_hh  = (rng.uniform(-1,1,(H,H)) * scale(H+H)).astype(np.float32)
        self.b_h   = np.zeros(H, np.float32)
        self.W_hy  = (rng.uniform(-1,1,(H,C)) * scale(H+C)).astype(np.float32)
        self.b_y   = np.zeros(C, np.float32)
        self.params = [self.W_emb, self.W_xh, self.W_hh, self.b_h, self.W_hy, self.b_y]
        self.grads  = [np.zeros_like(p) for p in self.params]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X, cache=True):
        N, L = X.shape
        H, E, C = self.H, self.E, self.C
        emb = self.W_emb[X]                     # (N, L, E)
        h = np.zeros((N, H), np.float32)
        hs = np.zeros((N, L, H), np.float32) if cache else None
        for t in range(L):
            xh = emb[:, t] @ self.W_xh
            hh = h @ self.W_hh
            h = np.tanh(xh + hh + self.b_h, dtype=np.float32)
            if cache:
                hs[:, t] = h
        logits = h @ self.W_hy + self.b_y
        if cache:
            self.cache = (X, emb, hs, h)
        return logits

    def backward(self, dlogits):
        X, emb, hs, h_last = self.cache
        N, L = X.shape
        H, E, C = self.H, self.E, self.C
        # output layer
        self.grads[4] = h_last.T @ dlogits + L2 * self.W_hy
        self.grads[5] = dlogits.sum(0)
        dh = dlogits @ self.W_hy.T
        # RNN unrolled
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h  = np.zeros_like(self.b_h)
        dW_emb = np.zeros_like(self.W_emb)
        dh_next = np.zeros((N, H), np.float32)
        for t in reversed(range(L)):
            h_t = hs[:, t]
            h_prev = hs[:, t-1] if t>0 else np.zeros((N,H),np.float32)
            dt = (1 - h_t**2) * (dh + dh_next)
            db_h += dt.sum(0)
            dW_xh += emb[:, t].T @ dt
            dW_hh += h_prev.T @ dt
            dh_next = dt @ self.W_hh.T
            dW_emb[X[:, t]] += dt @ self.W_xh.T
        self.grads[1] = dW_xh + L2 * self.W_xh
        self.grads[2] = dW_hh + L2 * self.W_hh
        self.grads[3] = db_h
        self.grads[0] = dW_emb + L2 * self.W_emb

    def adam_step(self, lr):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, self.grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m_hat = self.m[i] / (1 - 0.9**self.t)
            v_hat = self.v[i] / (1 - 0.999**self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_eval(model, X, y, lr, epochs, batch, rng, verbose=False):
    n = X.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        total_loss = 0.0
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            logits = model.forward(X[idx])
            loss, dlogits = softmax_cross_entropy(logits, y[idx])
            model.backward(dlogits)
            model.adam_step(lr)
            total_loss += loss * len(idx)
        if verbose:
            print(f"epoch {ep+1}: loss={total_loss/n:.4f}", file=sys.stderr)

def accuracy(model, X, y):
    logits = model.forward(X, cache=False)
    pred = logits.argmax(1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    V = 65  # from class_chars length
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # hyperparameter grid
    grid = [
        (32, 16, 3e-3),
        (64, 32, 3e-3),
        (64, 32, 1e-3),
        (128, 64, 1e-3),
    ]
    best_acc, best_cfg = -1, None
    for H, E, lr in grid:
        rng = np.random.default_rng(SEED)
        model = RNN(H, E, C, V, rng)
        train_eval(model, X_tr, y_tr, lr, epochs=5, batch=BATCH, rng=rng)
        acc = accuracy(model, X_val, y_val)
        print(f"cfg H={H} E={E} lr={lr}: val_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc, best_cfg = acc, (H, E, lr)

    H, E, lr = best_cfg
    print(f"best: H={H} E={E} lr={lr} val_acc={best_acc:.4f}", file=sys.stderr)
    rng = np.random.default_rng(SEED)
    model = RNN(H, E, C, V, rng)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    train_eval(model, X, y, lr, epochs=epochs, batch=BATCH, rng=rng)

    # write weights
    out = struct.pack("<5i", 0x524E4E31, d, C, H, E)
    for p in model.params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], H = hd[3], E = hd[4];
    if (d != 16 || C != 65 || H < 1 || E < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + 4L*(65*E + E*H + H*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *W_emb = (const float *)(hd + 5);
    const float *W_xh  = W_emb + 65*E;
    const float *W_hh  = W_xh  + E*H;
    const float *b_h   = W_hh  + H*H;
    const float *W_hy  = b_h   + H;
    const float *b_y   = W_hy  + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *emb = (float *)malloc(E * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = W_emb + xi[t] * E;
            memcpy(emb, e, E * sizeof(float));
            // xh = emb @ W_xh
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k = 0; k < E; k++) sum += emb[k] * W_xh[k*H + j];
                h_new[j] = sum;
            }
            // hh = h @ W_hh
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[k*H + j];
                h_new[j] += sum + b_h[j];
                h_new[j] = tanhf(h_new[j]);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j*C + c];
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