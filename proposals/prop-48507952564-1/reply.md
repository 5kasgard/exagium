```hypothesis
We propose label-gru: a small GRU with byte embeddings (256×D) and hidden size H, processing the 16-byte context sequentially. GRUs capture longer-range dependencies better than n-grams and should beat interpolated Kneser-Ney (dev 0.5157) because they learn distributed representations and non-linear dynamics. If dev accuracy ≤ 0.5157 or inference cost exceeds label-gbdt, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED_BASE = 12345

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

def softmax_cross_entropy(logits, targets):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(targets)), targets] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(targets)), targets] -= 1.0
    grad /= len(targets)
    return loss, grad.astype(np.float32)

def init_params(D, H, C, rng):
    # Embedding: 256 x D
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    # GRU gates: W_z, W_r, W_h each H x (D+H)
    scale = math.sqrt(6.0 / (D + H + H))
    W_z = (rng.uniform(-1, 1, (H, D + H)) * scale).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    W_r = (rng.uniform(-1, 1, (H, D + H)) * scale).astype(np.float32)
    b_r = np.zeros(H, np.float32)
    W_h = (rng.uniform(-1, 1, (H, D + H)) * scale).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # Output: C x H
    W_out = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    return [E, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out]

def forward_gru(X_batch, params, cache=False):
    E, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out = params
    B, T = X_batch.shape
    H = b_z.shape[0]
    D = E.shape[1]
    h = np.zeros((B, H), np.float32)
    if cache:
        caches = []
    for t in range(T):
        x_t = E[X_batch[:, t]]  # (B, D)
        concat = np.concatenate([x_t, h], axis=1)  # (B, D+H)
        z = sigmoid(concat @ W_z.T + b_z)
        r = sigmoid(concat @ W_r.T + b_r)
        concat2 = np.concatenate([x_t, r * h], axis=1)
        h_tilde = tanh(concat2 @ W_h.T + b_h)
        h = (1 - z) * h + z * h_tilde
        if cache:
            caches.append((x_t, h, concat, z, r, concat2, h_tilde))
    logits = h @ W_out.T + b_out
    if cache:
        return logits, h, caches
    return logits, h

def backward_gru(X_batch, y_batch, params, logits, caches):
    E, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out = params
    B, T = X_batch.shape
    H = b_z.shape[0]
    D = E.shape[1]
    C = b_out.shape[0]
    # Output gradient
    _, grad_logits = softmax_cross_entropy(logits, y_batch)
    grad_W_out = grad_logits.T @ caches[-1][1]  # (C, H)
    grad_b_out = grad_logits.sum(axis=0)
    grad_h = grad_logits @ W_out  # (B, H)
    # Gradients for GRU params
    grad_W_z = np.zeros_like(W_z)
    grad_b_z = np.zeros_like(b_z)
    grad_W_r = np.zeros_like(W_r)
    grad_b_r = np.zeros_like(b_r)
    grad_W_h = np.zeros_like(W_h)
    grad_b_h = np.zeros_like(b_h)
    grad_E = np.zeros_like(E)
    # Backprop through time
    for t in reversed(range(T)):
        x_t, h_t, concat, z, r, concat2, h_tilde = caches[t]
        h_prev = caches[t-1][1] if t > 0 else np.zeros((B, H), np.float32)
        # dh = grad_h + (from next step) but we accumulate in grad_h
        # h = (1-z)*h_prev + z*h_tilde
        grad_h_tilde = grad_h * z
        grad_z = grad_h * (h_tilde - h_prev)
        # h_tilde = tanh(concat2 @ W_h.T + b_h)
        grad_tanh = grad_h_tilde * (1 - h_tilde**2)
        grad_W_h += grad_tanh.T @ concat2
        grad_b_h += grad_tanh.sum(axis=0)
        grad_concat2 = grad_tanh @ W_h
        grad_x_t_2 = grad_concat2[:, :D]
        grad_rh = grad_concat2[:, D:]
        # r*h elementwise
        grad_r = grad_rh * h_prev
        grad_h_prev_from_rh = grad_rh * r
        # concat2 = [x_t, r*h_prev]
        # z = sigmoid(concat @ W_z.T + b_z)
        grad_sig_z = grad_z * z * (1 - z)
        grad_W_z += grad_sig_z.T @ concat
        grad_b_z += grad_sig_z.sum(axis=0)
        grad_concat_z = grad_sig_z @ W_z
        # r = sigmoid(concat @ W_r.T + b_r)
        grad_sig_r = grad_r * r * (1 - r)
        grad_W_r += grad_sig_r.T @ concat
        grad_b_r += grad_sig_r.sum(axis=0)
        grad_concat_r = grad_sig_r @ W_r
        # concat = [x_t, h_prev]
        grad_concat = grad_concat_z + grad_concat_r
        grad_x_t_1 = grad_concat[:, :D]
        grad_h_prev_from_concat = grad_concat[:, D:]
        # Total grad for x_t
        grad_x_t = grad_x_t_1 + grad_x_t_2
        # Accumulate embedding gradients
        for i in range(B):
            idx = X_batch[i, t]
            grad_E[idx] += grad_x_t[i]
        # Total grad for h_prev
        grad_h = grad_h_prev_from_concat + grad_h_prev_from_rh
    return [grad_E, grad_W_z, grad_b_z, grad_W_r, grad_b_r, grad_W_h, grad_b_h, grad_W_out, grad_b_out]

def adam_step(params, grads, state, t, lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_gru(X_train, y_train, X_val, y_val, cfg, init_params=None):
    D, H, C = cfg['D'], cfg['H'], 65
    rng = np.random.default_rng(cfg.get('seed', SEED_BASE))
    if init_params is None:
        params = init_params(D, H, C, rng)
    else:
        params = init_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_train.shape[0]
    batch_size = cfg['batch']
    epochs = cfg['epochs']
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X_train[idx], y_train[idx]
            logits, h, caches = forward_gru(Xb, params, cache=True)
            grads = backward_gru(Xb, yb, params, logits, caches)
            t += 1
            adam_step(params, grads, state, t, lr=cfg['lr'])
    return params

def evaluate_gru(X, y, params):
    logits, _ = forward_gru(X, params, cache=False)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def write_weights(path, params, cfg, card):
    E, W_z, b_z, W_r, b_r, W_h, b_h, W_out, b_out = params
    D, H, C = cfg['D'], cfg['H'], 65
    d = card["input"]["bytes"]
    magic = 0x47525531  # GRU1
    # Compute total size
    total = 16  # header: 4 int32 + 1 int32? Actually we write 5 int32: magic, d, D, H, C
    total += 4 * (256 * D + 3 * H * (D + H) + 3 * H + C * H + C)
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", magic, d, D, H, C))
        f.write(E.astype("<f4").tobytes())
        f.write(W_z.astype("<f4").tobytes())
        f.write(b_z.astype("<f4").tobytes())
        f.write(W_r.astype("<f4").tobytes())
        f.write(b_r.astype("<f4").tobytes())
        f.write(W_h.astype("<f4").tobytes())
        f.write(b_h.astype("<f4").tobytes())
        f.write(W_out.astype("<f4").tobytes())
        f.write(b_out.astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_all.shape[0]
    split = int(0.8 * N)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    configs = [
        {"D": 32, "H": 64, "lr": 0.001, "batch": 64, "epochs": 10, "seed": SEED_BASE + 0},
        {"D": 64, "H": 64, "lr": 0.001, "batch": 64, "epochs": 10, "seed": SEED_BASE + 1},
        {"D": 32, "H": 128, "lr": 0.001, "batch": 64, "epochs": 10, "seed": SEED_BASE + 2},
    ]

    best_acc = -1.0
    best_params = None
    best_cfg = None

    for cfg in configs:
        params = train_gru(X_train, y_train, X_tune, y_tune, cfg)
        acc = evaluate_gru(X_tune, y_tune, params)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_cfg = cfg

    # Retrain on full data with best config, starting from best_params (warm start)
    final_params = train_gru(X_all, y_all, None, None, best_cfg, init_params=best_params)
    write_weights(sys.argv[4], final_params, best_cfg, card)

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

static float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (256L * D + 3L * H * (D + H) + 3L * H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W_z = E + 256 * D;
    const float *b_z = W_z + H * (D + H);
    const float *W_r = b_z + H;
    const float *b_r = W_r + H * (D + H);
    const float *W_h = b_r + H;
    const float *b_h = W_h + H * (D + H);
    const float *W_out = b_h + H;
    const float *b_out = W_out + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_t = malloc(D * sizeof(float));
    float *concat = malloc((D + H) * sizeof(float));
    float *concat2 = malloc((D + H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *emb = E + (long)xi[t] * D;
            memcpy(x_t, emb, D * sizeof(float));
            // concat = [x_t, h]
            memcpy(concat, x_t, D * sizeof(float));
            memcpy(concat + D, h, H * sizeof(float));
            // z = sigmoid(concat * W_z + b_z)
            for (int u = 0; u < H; u++) {
                float sum = b_z[u];
                const float *w = W_z + (long)u * (D + H);
                for (int v = 0; v < D + H; v++) sum += concat[v] * w[v];
                z[u] = sigmoid_f(sum);
            }
            // r = sigmoid(concat * W_r + b_r)
            for (int u = 0; u < H; u++) {
                float sum = b_r[u];
                const float *w = W_r + (long)u * (D + H);
                for (int v = 0; v < D + H; v++) sum += concat[v] * w[v];
                r[u] = sigmoid_f(sum);
            }
            // concat2 = [x_t, r * h]
            memcpy(concat2, x_t, D * sizeof(float));
            for (int u = 0; u < H; u++) concat2[D + u] = r[u] * h[u];
            // h_tilde = tanh(concat2 * W_h + b_h)
            for (int u = 0; u < H; u++) {
                float sum = b_h[u];
                const float *w = W_h + (long)u * (D + H);
                for (int v = 0; v < D + H; v++) sum += concat2[v] * w[v];
                h_tilde[u] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int u = 0; u < H; u++) h[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
        }
        // logits = h * W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            const float *w = W_out + (long)c * H;
            for (int u = 0; u < H; u++) sum += h[u] * w[u];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```