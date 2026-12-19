```hypothesis
The anomaly patterns (spike, level shift, frequency change) are local in time. A small 1D convolution with global max pooling can detect these translation-invariant patterns better than a linear per-position model. The model uses F=8 filters of kernel size 3, ReLU, max pooling over 62 positions, and a linear classifier. It has few parameters (~8*3 + 8 + 8*2 + 2 = 62 floats) and low inference cost (≈ 8*62*3 ≈ 1500 multiply-adds). If dev accuracy does not exceed label-linear, or if CPU cost per item is higher, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345
LR_GRID = [0.001, 0.003, 0.01]
F_GRID = [4, 8, 16]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X):
    return (X.astype(np.float32) - 127.5) / 127.5

def sliding_window(X, k=3):
    # X: (N, 64) -> (N, 62, 3)
    return np.lib.stride_tricks.sliding_window_view(X, (k,), axis=1)

def init_params(F, rng):
    W = rng.uniform(-0.1, 0.1, (F, 3)).astype(np.float32)
    b = np.zeros(F, np.float32)
    V = rng.uniform(-0.1, 0.1, (F, 2)).astype(np.float32)
    c_bias = np.zeros(2, np.float32)
    return W, b, V, c_bias

def forward(X_win, W, b, V, c_bias):
    # X_win: (B, 62, 3)
    conv = X_win @ W.T + b          # (B, 62, F)
    relu = np.maximum(conv, 0)
    pool = np.max(relu, axis=1)     # (B, F)
    scores = pool @ V + c_bias      # (B, 2)
    return conv, relu, pool, scores

def loss_and_grad(X_win, y, conv, relu, pool, scores, W, b, V, c_bias):
    B = X_win.shape[0]
    # softmax + cross-entropy
    max_s = np.max(scores, axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    ce = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    reg = L2 * (np.sum(W*W) + np.sum(V*V))
    loss = ce + reg

    d_scores = probs.copy()
    d_scores[np.arange(B), y] -= 1
    d_scores /= B

    d_V = pool.T @ d_scores + 2 * L2 * V
    d_c_bias = np.sum(d_scores, axis=0)
    d_pool = d_scores @ V.T                     # (B, F)

    # max pool backward
    d_relu = np.zeros_like(relu)
    max_idx = np.argmax(relu, axis=1)           # (B, F)
    for f in range(W.shape[0]):
        d_relu[np.arange(B), max_idx[:, f], f] = d_pool[:, f]

    # ReLU backward
    d_conv = d_relu * (relu > 0)                # (B, 62, F)

    # conv backward
    d_W = np.einsum('bif,bik->fk', d_conv, X_win) + 2 * L2 * W
    d_b = np.sum(d_conv, axis=(0,1))
    d_X_win = d_conv @ W                        # (B, 62, 3)

    # accumulate to input gradient (not needed for training but for completeness)
    # d_X = np.zeros((B, 64), np.float32)
    # for k in range(3):
    #     d_X[:, k:k+62] += d_X_win[:, :, k]

    return loss, d_W, d_b, d_V, d_c_bias

def train_model(X, y, F, lr, rng, epochs=MAX_EPOCHS, verbose=False):
    X_win = sliding_window(X)
    n = X.shape[0]
    W, b, V, c_bias = init_params(F, rng)
    # Adam state
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_cb, v_cb = np.zeros_like(c_bias), np.zeros_like(c_bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    best_loss = float('inf')
    best_params = None
    wait = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb_win = X_win[idx]
            yb = y[idx]
            conv, relu, pool, scores = forward(xb_win, W, b, V, c_bias)
            loss, d_W, d_b, d_V, d_cb = loss_and_grad(xb_win, yb, conv, relu, pool, scores, W, b, V, c_bias)
            t += 1
            # Adam updates
            for param, grad, m, v in [(W, d_W, m_W, v_W), (b, d_b, m_b, v_b),
                                      (V, d_V, m_V, v_V), (c_bias, d_cb, m_cb, v_cb)]:
                m *= beta1; m += (1-beta1)*grad
                v *= beta2; v += (1-beta2)*grad*grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validation loss on full training set (could use a separate val set, but we'll monitor training loss for early stopping)
        # For early stopping we need a validation set; we'll handle that outside.
        if verbose:
            print(f"epoch {epoch+1}, loss {loss:.4f}")
    return W, b, V, c_bias

def evaluate(X, y, W, b, V, c_bias):
    X_win = sliding_window(X)
    _, _, _, scores = forward(X_win, W, b, V, c_bias)
    preds = np.argmax(scores, axis=1)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    X_norm = normalize(X)
    n = X_norm.shape[0]
    # last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_val = X_norm[:split], X_norm[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_params = None
    best_epoch = 0

    # Grid search on tuning split
    for F in F_GRID:
        for lr in LR_GRID:
            rng_cfg = np.random.default_rng(SEED + F*100 + int(lr*10000))
            # Train with early stopping on validation
            X_tr_win = sliding_window(X_tr)
            n_tr = X_tr.shape[0]
            W, b, V, c_bias = init_params(F, rng_cfg)
            m_W, v_W = np.zeros_like(W), np.zeros_like(W)
            m_b, v_b = np.zeros_like(b), np.zeros_like(b)
            m_V, v_V = np.zeros_like(V), np.zeros_like(V)
            m_cb, v_cb = np.zeros_like(c_bias), np.zeros_like(c_bias)
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            t = 0
            best_val_loss = float('inf')
            best_epoch_cfg = 0
            wait = 0
            for epoch in range(MAX_EPOCHS):
                order = rng_cfg.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx = order[s:s+BATCH]
                    xb_win = X_tr_win[idx]
                    yb = y_tr[idx]
                    conv, relu, pool, scores = forward(xb_win, W, b, V, c_bias)
                    loss, d_W, d_b, d_V, d_cb = loss_and_grad(xb_win, yb, conv, relu, pool, scores, W, b, V, c_bias)
                    t += 1
                    for param, grad, m, v in [(W, d_W, m_W, v_W), (b, d_b, m_b, v_b),
                                              (V, d_V, m_V, v_V), (c_bias, d_cb, m_cb, v_cb)]:
                        m *= beta1; m += (1-beta1)*grad
                        v *= beta2; v += (1-beta2)*grad*grad
                        m_hat = m / (1 - beta1**t)
                        v_hat = v / (1 - beta2**t)
                        param -= lr * m_hat / (np.sqrt(v_hat) + eps)
                # validation
                val_acc = evaluate(X_val, y_val, W, b, V, c_bias)
                val_loss = -np.log(val_acc + 1e-12)  # proxy
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch_cfg = epoch + 1
                    wait = 0
                    # store best params for this cfg
                    best_params_cfg = (W.copy(), b.copy(), V.copy(), c_bias.copy())
                else:
                    wait += 1
                    if wait >= PATIENCE:
                        break
            # evaluate best epoch on validation
            W_b, b_b, V_b, cb_b = best_params_cfg
            acc = evaluate(X_val, y_val, W_b, b_b, V_b, cb_b)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (F, lr)
                best_params = best_params_cfg
                best_epoch = best_epoch_cfg

    print(f"Best config: F={best_cfg[0]}, lr={best_cfg[1]}, epochs={best_epoch}, val_acc={best_acc:.4f}")

    # Retrain on all data for best_epoch epochs
    F, lr = best_cfg
    rng_final = np.random.default_rng(SEED)
    X_all_win = sliding_window(X_norm)
    n_all = X_norm.shape[0]
    W, b, V, c_bias = init_params(F, rng_final)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_cb, v_cb = np.zeros_like(c_bias), np.zeros_like(c_bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(best_epoch):
        order = rng_final.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            xb_win = X_all_win[idx]
            yb = y[idx]
            conv, relu, pool, scores = forward(xb_win, W, b, V, c_bias)
            loss, d_W, d_b, d_V, d_cb = loss_and_grad(xb_win, yb, conv, relu, pool, scores, W, b, V, c_bias)
            t += 1
            for param, grad, m, v in [(W, d_W, m_W, v_W), (b, d_b, m_b, v_b),
                                      (V, d_V, m_V, v_V), (c_bias, d_cb, m_cb, v_cb)]:
                m *= beta1; m += (1-beta1)*grad
                v *= beta2; v += (1-beta2)*grad*grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Format: magic "ANOM" (4 bytes), int32 F, int32 K, int32 C, then floats: W (F*3), b (F), V (F*2), c_bias (2)
    magic = b'ANOM'
    K = 3
    out = magic
    out += struct.pack("<iii", F, K, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c_bias.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    // check magic "ANOM"
    if (memcmp(wb, "ANOM", 4) != 0) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int F = hd[0], K = hd[1], C = hd[2];
    if (K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: 4 + 12 + 4*(F*3 + F + F*2 + 2)
    long expected = 16 + 4L * (F*3 + F + F*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *params = (float *)(wb + 16);
    float *W = params;                     // F*3
    float *b = W + F*3;                    // F
    float *V = b + F;                      // F*2
    float *c_bias = V + F*2;               // 2

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float max_vals[16]; // max F=16
    float scores[2];
    float conv_val;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;
        // init max_vals to -inf
        for (int f = 0; f < F; f++) max_vals[f] = -1e30f;
        // convolution with kernel size 3, valid (62 positions)
        for (int p = 0; p <= 61; p++) {
            for (int f = 0; f < F; f++) {
                conv_val = b[f];
                for (int kk = 0; kk < 3; kk++) {
                    conv_val += W[f*3 + kk] * xf[p + kk];
                }
                if (conv_val > 0.0f && conv_val > max_vals[f]) max_vals[f] = conv_val;
            }
        }
        // linear layer
        scores[0] = c_bias[0];
        scores[1] = c_bias[1];
        for (int f = 0; f < F; f++) {
            scores[0] += max_vals[f] * V[f*2 + 0];
            scores[1] += max_vals[f] * V[f*2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```