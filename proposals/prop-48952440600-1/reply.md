```hypothesis
We propose label-gru, a gated recurrent unit with learned byte embeddings. It processes the 16-byte context sequentially, capturing long-range dependencies that n-grams and feedforward nets miss. If dev accuracy does not exceed label-kn (0.5157) or inference cost per item is significantly higher than label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys, os

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

SEED = 1
BATCH = 64
LR = 3e-3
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

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def gru_forward(emb, W_z, W_r, W_h, b_z, b_r, b_h, inputs, h0):
    # inputs: (batch, seq_len) int32
    batch, seq_len = inputs.shape
    E = emb.shape[1]
    H = W_z.shape[1]
    h = h0.copy()
    cache = []
    for t in range(seq_len):
        x = emb[inputs[:, t]]  # (batch, E)
        concat = np.concatenate([x, h], axis=1)  # (batch, E+H)
        z = sigmoid(concat @ W_z + b_z)
        r = sigmoid(concat @ W_r + b_r)
        concat_r = np.concatenate([x, r * h], axis=1)
        h_tilde = tanh(concat_r @ W_h + b_h)
        h_new = (1 - z) * h + z * h_tilde
        cache.append((x, h, z, r, h_tilde, concat, concat_r))
        h = h_new
    return h, cache

def gru_backward(cache, dh_next, W_z, W_r, W_h, H, E):
    batch = cache[0][0].shape[0]
    dW_z = np.zeros_like(W_z)
    dW_r = np.zeros_like(W_r)
    dW_h = np.zeros_like(W_h)
    db_z = np.zeros_like(W_z[0])
    db_r = np.zeros_like(W_r[0])
    db_h = np.zeros_like(W_h[0])
    d_emb = np.zeros((256, E), dtype=np.float32)
    dh = dh_next
    for t in reversed(range(len(cache))):
        x, h_prev, z, r, h_tilde, concat, concat_r = cache[t]
        # h_new = (1-z)*h_prev + z*h_tilde
        dz = dh * (h_tilde - h_prev)
        dh_tilde = dh * z
        dh_prev = dh * (1 - z)
        # z = sigmoid(concat @ W_z + b_z)
        dz_pre = dz * z * (1 - z)
        dW_z += concat.T @ dz_pre
        db_z += dz_pre.sum(axis=0)
        dconcat_z = dz_pre @ W_z.T
        # r = sigmoid(concat @ W_r + b_r)
        dr_pre = (dh_tilde * (1 - h_tilde**2) @ W_h.T[:, E:]) * (r * (1 - r))
        dW_r += concat.T @ dr_pre
        db_r += dr_pre.sum(axis=0)
        dconcat_r = dr_pre @ W_r.T
        # h_tilde = tanh(concat_r @ W_h + b_h)
        dh_tilde_pre = dh_tilde * (1 - h_tilde**2)
        dW_h += concat_r.T @ dh_tilde_pre
        db_h += dh_tilde_pre.sum(axis=0)
        dconcat_r += dh_tilde_pre @ W_h.T
        # split gradients
        dx1 = dconcat_z[:, :E] + dconcat_r[:, :E]
        dh_prev += dconcat_z[:, E:] + dconcat_r[:, E:] * r
        # accumulate embedding gradients
        np.add.at(d_emb, inputs[:, t], dx1)
        dh = dh_prev
    return d_emb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dh

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # split tuning (last 20%)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # hyperparameter grid
    configs = [
        {"E": 16, "H": 64, "lr": 1e-3, "epochs": 10},
        {"E": 32, "H": 64, "lr": 3e-3, "epochs": 10},
        {"E": 32, "H": 128, "lr": 1e-3, "epochs": 10},
    ]

    best_acc = -1
    best_cfg = None
    best_params = None

    for cfg in configs:
        E, H, lr, epochs = cfg["E"], cfg["H"], cfg["lr"], cfg["epochs"]
        # init
        emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
        W_z = (rng.uniform(-1, 1, (E + H, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        W_r = (rng.uniform(-1, 1, (E + H, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        W_h = (rng.uniform(-1, 1, (E + H, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        b_z = np.zeros(H, np.float32)
        b_r = np.zeros(H, np.float32)
        b_h = np.zeros(H, np.float32)
        W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b_out = np.zeros(C, np.float32)

        params = [emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0

        n_train = X_train.shape[0]
        for ep in range(epochs):
            order = rng.permutation(n_train)
            for s in range(0, n_train, BATCH):
                idx = order[s:s+BATCH]
                xb, yb = X_train[idx], y_train[idx]
                h0 = np.zeros((len(yb), H), np.float32)
                h_last, cache = gru_forward(emb, W_z, W_r, W_h, b_z, b_r, b_h, xb, h0)
                logits = h_last @ W_out + b_out
                loss, grad = softmax_cross_entropy(logits, yb)
                # backprop output
                dW_out = h_last.T @ grad
                db_out = grad.sum(axis=0)
                dh = grad @ W_out.T
                # backprop GRU
                d_emb, dW_z, dW_r, dW_h, db_z, db_r, db_h, _ = gru_backward(cache, dh, W_z, W_r, W_h, H, E)
                # add L2
                for p, dp in zip(params, [d_emb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]):
                    dp += L2 * p
                # Adam update
                t += 1
                grads = [d_emb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # evaluate on tune
        h0 = np.zeros((X_tune.shape[0], H), np.float32)
        h_last, _ = gru_forward(emb, W_z, W_r, W_h, b_z, b_r, b_h, X_tune, h0)
        logits = h_last @ W_out + b_out
        preds = logits.argmax(axis=1)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = [p.copy() for p in params]

    # retrain best on full data
    cfg = best_cfg
    E, H, lr, epochs = cfg["E"], cfg["H"], cfg["lr"], min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out = best_params

    params = [emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            h0 = np.zeros((len(yb), H), np.float32)
            h_last, cache = gru_forward(emb, W_z, W_r, W_h, b_z, b_r, b_h, xb, h0)
            logits = h_last @ W_out + b_out
            loss, grad = softmax_cross_entropy(logits, yb)
            dW_out = h_last.T @ grad
            db_out = grad.sum(axis=0)
            dh = grad @ W_out.T
            d_emb, dW_z, dW_r, dW_h, db_z, db_r, db_h, _ = gru_backward(cache, dh, W_z, W_r, W_h, H, E)
            for p, dp in zip(params, [d_emb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]):
                dp += L2 * p
            t += 1
            grads = [d_emb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x4C555247  # 'GRUL'
    emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out = params
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C555247) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20
        + (long)256 * E
        + (long)(E + H) * H * 3
        + (long)H * 3
        + (long)H * C
        + (long)C;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_z = p; p += (E + H) * H;
    const float *W_r = p; p += (E + H) * H;
    const float *W_h = p; p += (E + H) * H;
    const float *b_z = p; p += H;
    const float *b_r = p; p += H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E + H) * sizeof(float));
    float *concat_r = malloc((E + H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            // concat = [e; h]
            memcpy(concat, e, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            // z = sigmoid(concat @ W_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * W_z[k * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(concat @ W_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * W_r[k * H + j];
                r[j] = sigmoidf(sum);
            }
            // concat_r = [e; r * h]
            memcpy(concat_r, e, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];
            // h_tilde = tanh(concat_r @ W_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E + H; k++) sum += concat_r[k] * W_h[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // logits = h @ W_out + b_out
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