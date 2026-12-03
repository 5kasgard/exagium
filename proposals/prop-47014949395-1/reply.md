```hypothesis
Family: label-embed-mlp (positional embeddings + one hidden ReLU layer).
Why: Character prediction benefits from positional context; embeddings compress 16×256 one-hots into dense vectors, allowing a wider hidden layer at similar FLOPs. Interpolated Kneser-Ney (label-kn) is strong but cannot capture longer-range nonlinear interactions that a small MLP can.
Failure signal: Dev accuracy ≤ 0.5157 or inference cost ≥ label-kn (≈211k ns/item).
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameter grid searched on the tuning split (last 20% of train.in)
EMBED_DIMS = [8, 16, 32]
HIDDEN_SIZES = [64, 128, 256]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_SEARCH = 10
MAX_EPOCHS_FULL = 20
SAMPLES_PER_EPOCH = 600000  # same as label-linear

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_embeddings(d, E, rng):
    # d positions, 256 values each, E dims; Xavier uniform
    scale = math.sqrt(6.0 / (256 + E))
    return (rng.uniform(-scale, scale, (d, 256, E))).astype(np.float32)

def init_linear(fan_in, fan_out, rng):
    scale = math.sqrt(6.0 / (fan_in + fan_out))
    W = (rng.uniform(-scale, scale, (fan_in, fan_out))).astype(np.float32)
    b = np.zeros(fan_out, np.float32)
    return W, b

def forward(emb, W1, b1, W2, b2, X):
    # X: (n, d) uint8
    n, d = X.shape
    E = emb.shape[2]
    H = W1.shape[1]
    # embed: (n, d*E)
    emb_vec = np.empty((n, d * E), np.float32)
    for j in range(d):
        emb_vec[:, j*E:(j+1)*E] = emb[j, X[:, j]]
    # hidden
    h = emb_vec @ W1 + b1
    h = np.maximum(h, 0, dtype=np.float32)  # ReLU
    # logits
    logits = h @ W2 + b2
    return logits

def loss_grad(logits, y):
    # logits (n, C), y (n,)
    n = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_log)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # gradient w.r.t logits

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_loop(emb, W1, b1, W2, b2, X_tr, y_tr, X_val, y_val, epochs, rng):
    n = X_tr.shape[0]
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            n_b, d = xb.shape
            E = emb.shape[2]
            H = W1.shape[1]
            emb_vec = np.empty((n_b, d * E), np.float32)
            for j in range(d):
                emb_vec[:, j*E:(j+1)*E] = emb[j, xb[:, j]]
            h = emb_vec @ W1 + b1
            h_relu = np.maximum(h, 0, dtype=np.float32)
            logits = h_relu @ W2 + b2
            # loss grad
            g_logits = loss_grad(logits, yb)
            # backprop
            g_W2 = h_relu.T @ g_logits
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0.0  # ReLU grad
            g_W1 = emb_vec.T @ g_h
            g_b1 = g_h.sum(axis=0)
            # embedding grads
            g_emb = np.zeros_like(emb)
            for j in range(d):
                g_emb[j, xb[:, j]] += g_h[:, j*E:(j+1)*E]
            # L2
            g_W1 += L2 * W1
            g_W2 += L2 * W2
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        val_logits = forward(emb, W1, b1, W2, b2, X_val)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    # split: last 20% for tuning
    n_val = n // 5
    n_tr = n - n_val
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_val, y_val = X[n_tr:], y[n_tr:]

    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1.0
    best_cfg = None

    for E in EMBED_DIMS:
        for H in HIDDEN_SIZES:
            emb = init_embeddings(d, E, rng)
            W1, b1 = init_linear(d * E, H, rng)
            W2, b2 = init_linear(H, C, rng)
            params, val_acc = train_loop(emb, W1, b1, W2, b2, X_tr, y_tr, X_val, y_val, MAX_EPOCHS_SEARCH, rng)
            if val_acc > best_score:
                best_score = val_acc
                best_cfg = (E, H)
                best_params = params
            print(f"E={E} H={H} val_acc={val_acc:.4f}", file=sys.stderr)

    print(f"Best config: E={best_cfg[0]} H={best_cfg[1]} val_acc={best_score:.4f}", file=sys.stderr)

    # retrain on full data
    E, H = best_cfg
    emb = init_embeddings(d, E, rng)
    W1, b1 = init_linear(d * E, H, rng)
    W2, b2 = init_linear(H, C, rng)
    params, _ = train_loop(emb, W1, b1, W2, b2, X, y, X_val, y_val, MAX_EPOCHS_FULL, rng)
    emb, W1, b1, W2, b2 = params

    # save weights
    magic = 0x454D4244  # "EMBD"
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_vec = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_vec + j * E, e, E * sizeof(float));
        }

        // hidden = ReLU(emb_vec * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * E; f++) sum += emb_vec[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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