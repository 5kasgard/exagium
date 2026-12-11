```hypothesis
Family: label-embedlstm. A single-layer LSTM with learned character embeddings processes the 16-byte context sequentially. It should capture longer-range dependencies better than fixed-order n-grams and generalize via embeddings, beating Kneser-Ney on this structured text. If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid for tuning (last 20% of train.in)
GRID = [
    {"E": 32, "H": 64, "lr": 1e-3, "epochs": 30, "batch": 64, "l2": 1e-5},
    {"E": 32, "H": 128, "lr": 1e-3, "epochs": 30, "batch": 64, "l2": 1e-5},
    {"E": 64, "H": 64, "lr": 1e-3, "epochs": 30, "batch": 64, "l2": 1e-5},
    {"E": 64, "H": 128, "lr": 5e-4, "epochs": 30, "batch": 64, "l2": 1e-5},
]

MAGIC = 0x4C53544D  # "LSTM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_data(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]

def init_params(C, E, H):
    # embedding: C x E
    emb = (RNG.uniform(-0.1, 0.1, (C, E))).astype(np.float32)
    # LSTM: input->hidden (E x 4H), hidden->hidden (H x 4H), biases (4H,)
    W_ih = (RNG.uniform(-1, 1, (E, 4*H)) * math.sqrt(6.0 / E)).astype(np.float32)
    W_hh = (RNG.uniform(-1, 1, (H, 4*H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_ih = np.zeros(4*H, np.float32)
    b_hh = np.zeros(4*H, np.float32)
    # output: H x C
    W_out = (RNG.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    return [emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out]

def lstm_forward(params, X_seq, H):
    emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out = params
    C, E = emb.shape
    n, d = X_seq.shape
    assert d == 16
    h = np.zeros((n, H), np.float32)
    c = np.zeros((n, H), np.float32)
    # store for backward
    gates = np.zeros((n, d, 4*H), np.float32)
    c_t = np.zeros((n, d, H), np.float32)
    h_t = np.zeros((n, d, H), np.float32)
    c_t[:, -1, :] = c  # dummy, will overwrite
    h_t[:, -1, :] = h
    for t in range(d):
        x = emb[X_seq[:, t]]  # n x E
        gates_t = x @ W_ih + h @ W_hh + b_ih + b_hh
        i = 1 / (1 + np.exp(-gates_t[:, :H]))
        f = 1 / (1 + np.exp(-gates_t[:, H:2*H]))
        g = np.tanh(gates_t[:, 2*H:3*H])
        o = 1 / (1 + np.exp(-gates_t[:, 3*H:]))
        c = f * c + i * g
        h = o * np.tanh(c)
        gates[:, t, :] = gates_t
        c_t[:, t, :] = c
        h_t[:, t, :] = h
    logits = h @ W_out + b_out  # n x C
    return logits, (gates, c_t, h_t, h, c)

def lstm_backward(params, X_seq, y, logits, cache, H, l2):
    emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out = params
    gates, c_t, h_t, h_final, c_final = cache
    n, d = X_seq.shape
    C = b_out.shape[0]
    # softmax + cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # output layer gradients
    grad_W_out = h_final.T @ probs + l2 * W_out
    grad_b_out = probs.sum(axis=0)
    dh = probs @ W_out.T  # n x H
    dc = np.zeros((n, H), np.float32)
    # gradients for LSTM params
    grad_W_ih = np.zeros_like(W_ih)
    grad_W_hh = np.zeros_like(W_hh)
    grad_b_ih = np.zeros_like(b_ih)
    grad_b_hh = np.zeros_like(b_hh)
    grad_emb = np.zeros_like(emb)
    for t in reversed(range(d)):
        # dh from above + from next step (already in dh)
        # gates: n x 4H
        gates_t = gates[:, t, :]
        i = 1 / (1 + np.exp(-gates_t[:, :H]))
        f = 1 / (1 + np.exp(-gates_t[:, H:2*H]))
        g = np.tanh(gates_t[:, 2*H:3*H])
        o = 1 / (1 + np.exp(-gates_t[:, 3*H:]))
        c_prev = c_t[:, t-1, :] if t > 0 else np.zeros((n, H), np.float32)
        c_cur = c_t[:, t, :]
        tanh_c = np.tanh(c_cur)
        # gradients for gates
        do = dh * tanh_c
        dc += dh * o * (1 - tanh_c**2)
        di = dc * g
        df = dc * c_prev
        dg = dc * i
        dc = dc * f  # propagate to previous cell
        # gate derivatives
        di_ds = i * (1 - i)
        df_ds = f * (1 - f)
        dg_ds = 1 - g**2
        do_ds = o * (1 - o)
        dgates = np.concatenate([di * di_ds, df * df_ds, dg * dg_ds, do * do_ds], axis=1)
        # input to this step
        x_emb = emb[X_seq[:, t]]
        h_prev = h_t[:, t-1, :] if t > 0 else np.zeros((n, H), np.float32)
        # parameter gradients
        grad_W_ih += x_emb.T @ dgates
        grad_W_hh += h_prev.T @ dgates
        grad_b_ih += dgates.sum(axis=0)
        grad_b_hh += dgates.sum(axis=0)
        grad_emb[X_seq[:, t]] += dgates @ W_ih.T
        # propagate to previous hidden
        dh = dgates @ W_hh.T
    grad_W_out += l2 * W_out
    grad_W_ih += l2 * W_ih
    grad_W_hh += l2 * W_hh
    return [grad_emb, grad_W_ih, grad_W_hh, grad_b_ih, grad_b_hh, grad_W_out, grad_b_out]

def accuracy(params, X, y, H):
    logits, _ = lstm_forward(params, X, H)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, C, hp):
    E, H, lr, epochs, batch, l2 = hp["E"], hp["H"], hp["lr"], hp["epochs"], hp["batch"], hp["l2"]
    params = init_params(C, E, H)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X.shape[0]
    for ep in range(epochs):
        order = RNG.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            Xb, yb = X[idx], y[idx]
            logits, cache = lstm_forward(params, Xb, H)
            grads = lstm_backward(params, Xb, yb, logits, cache, H, l2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def pack_weights(params, d, C):
    emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out = params
    E = emb.shape[1]
    H = b_ih.shape[0] // 4
    # magic, d, E, H, C
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    return header + body

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    # split for tuning
    X_tr, y_tr, X_tune, y_tune = split_data(X, y)
    best_acc, best_hp, best_params = -1, None, None
    for hp in GRID:
        params = train_model(X_tr, y_tr, C, hp)
        acc = accuracy(params, X_tune, y_tune, hp["H"])
        if acc > best_acc:
            best_acc, best_hp, best_params = acc, hp, params
    # retrain on full data with best hp
    final_params = train_model(X, y, C, best_hp)
    out = pack_weights(final_params, d, C)
    open(sys.argv[4], "wb").write(out)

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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define IDX2(arr, i, j, ld) (arr[(i)*(ld) + (j)])

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x4C53544D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)C * E * 4
        + (size_t)E * 4*H * 4
        + (size_t)H * 4*H * 4
        + (size_t)4*H * 4
        + (size_t)4*H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(wb + 20);
    float *emb = p; p += C * E;
    float *W_ih = p; p += E * 4*H;
    float *W_hh = p; p += H * 4*H;
    float *b_ih = p; p += 4*H;
    float *b_hh = p; p += 4*H;
    float *W_out = p; p += H * C;
    float *b_out = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *gates = malloc(4*H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        memset(c, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            unsigned char ch = xi[t];
            // embedding lookup
            for (int e = 0; e < E; e++) x_emb[e] = emb[ch * E + e];
            // gates = x_emb * W_ih + h * W_hh + b_ih + b_hh
            for (int j = 0; j < 4*H; j++) {
                float sum = b_ih[j] + b_hh[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_ih[e * 4*H + j];
                for (int u = 0; u < H; u++) sum += h[u] * W_hh[u * 4*H + j];
                gates[j] = sum;
            }
            // LSTM update
            for (int u = 0; u < H; u++) {
                float i_g = 1.0f / (1.0f + expf(-gates[u]));
                float f_g = 1.0f / (1.0f + expf(-gates[H + u]));
                float g_g = tanhf(gates[2*H + u]);
                float o_g = 1.0f / (1.0f + expf(-gates[3*H + u]));
                c[u] = f_g * c[u] + i_g * g_g;
                h[u] = o_g * tanhf(c[u]);
            }
        }
        // output layer
        for (int c_idx = 0; c_idx < C; c_idx++) {
            float sum = b_out[c_idx];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[u * C + c_idx];
            logits[c_idx] = sum;
        }
        unsigned char best = 0;
        for (int c_idx = 1; c_idx < C; c_idx++) if (logits[c_idx] > logits[best]) best = (unsigned char)c_idx;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```