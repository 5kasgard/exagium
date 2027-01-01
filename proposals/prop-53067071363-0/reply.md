```hypothesis
Family: label-cnn1d — a tiny 1D CNN (valid convolution, ReLU, global max-pool, linear) with 4–16 filters, kernel 3–7.
Why: anomalies are local (spike) or change periodicity (frequency shift); convolutions detect such patterns translation-invariantly, and max-pooling aggregates “presence anywhere”. The model has <500 parameters, trains in seconds, and runs at ~1 µs/item.
Failure signal: dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 2027
VAL_RATIO = 0.2
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
L2 = 1e-4
BATCH = 64
EPOCHS_SEARCH = 30
EPOCHS_FINAL = 100
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    return (x.astype(np.float32) - 127.5) / 127.5

def sliding_window(x, k):
    # x: (batch, 64) -> (batch, 64-k+1, k)
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(x, window_shape=k, axis=1)

def conv_forward(x, w, b):
    # x: (batch, 64), w: (F, k), b: (F)
    batch, L = x.shape
    F, k = w.shape
    x_win = sliding_window(x, k)          # (batch, L-k+1, k)
    out = np.einsum('blk,fk->blf', x_win, w) + b  # (batch, L-k+1, F)
    return out

def relu_forward(x):
    return np.maximum(x, 0)

def maxpool_forward(x):
    # x: (batch, T, F) -> (batch, F), also return argmax for backward
    idx = np.argmax(x, axis=1)            # (batch, F)
    out = np.take_along_axis(x, idx[:, None, :], axis=1).squeeze(1)
    return out, idx

def linear_forward(x, w, b):
    # x: (batch, F), w: (F, C), b: (C)
    return x @ w + b

def softmax_cross_entropy(logits, y):
    # logits: (batch, C), y: (batch,)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def adam_step(params, grads, m, v, t, lr, beta1, beta2, eps, l2):
    for i, (p, g) in enumerate(zip(params, grads)):
        g = g + l2 * p
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
        m_hat = m[i] / (1 - beta1 ** t)
        v_hat = v[i] / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_model(X_train, y_train, X_val, y_val, F, k, epochs, seed):
    np.random.seed(seed)
    n, d = X_train.shape
    C = 2
    # He init for ReLU
    conv_w = np.random.randn(F, k).astype(np.float32) * np.sqrt(2.0 / k)
    conv_b = np.zeros(F, np.float32)
    fc_w = np.random.randn(F, C).astype(np.float32) * np.sqrt(2.0 / F)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_val_loss = float('inf')
    best_params = None
    patience = PATIENCE

    for ep in range(epochs):
        order = np.random.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_train[idx]
            yb = y_train[idx]

            # forward
            conv_out = conv_forward(xb, conv_w, conv_b)
            relu_out = relu_forward(conv_out)
            pool_out, pool_idx = maxpool_forward(relu_out)
            logits = linear_forward(pool_out, fc_w, fc_b)

            loss, dlogits = softmax_cross_entropy(logits, yb)

            # backward
            # linear
            dfc_w = pool_out.T @ dlogits
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T

            # maxpool
            drelu = np.zeros_like(relu_out)
            batch_size = dpool.shape[0]
            for f in range(F):
                drelu[np.arange(batch_size), pool_idx[:, f], f] = dpool[:, f]

            # relu
            dconv = drelu * (conv_out > 0)

            # conv
            xb_win = sliding_window(xb, k)
            dconv_w = np.einsum('blf,blk->fk', dconv, xb_win)
            dconv_b = dconv.sum(axis=(0,1))
            # dx not needed

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            adam_step(params, grads, m, v, t, LR, BETA1, BETA2, EPS, L2)
            conv_w, conv_b, fc_w, fc_b = params

        # validation
        conv_out = conv_forward(X_val, conv_w, conv_b)
        relu_out = relu_forward(conv_out)
        pool_out, _ = maxpool_forward(relu_out)
        logits = linear_forward(pool_out, fc_w, fc_b)
        val_loss, _ = softmax_cross_entropy(logits, y_val)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                break

    return best_params, best_val_loss

def evaluate(X, y, params):
    conv_w, conv_b, fc_w, fc_b = params
    conv_out = conv_forward(X, conv_w, conv_b)
    relu_out = relu_forward(conv_out)
    pool_out, _ = maxpool_forward(relu_out)
    logits = linear_forward(pool_out, fc_w, fc_b)
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    val_size = int(n * VAL_RATIO)
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    X_train_f = normalize(X_train)
    X_val_f = normalize(X_val)

    best_acc = -1
    best_cfg = None
    best_weights = None

    for F in [4, 8, 16]:
        for k in [3, 5, 7]:
            print(f"Trying F={F}, k={k}", file=sys.stderr)
            params, _ = train_model(X_train_f, y_train, X_val_f, y_val, F, k, EPOCHS_SEARCH, SEED)
            acc = evaluate(X_val_f, y_val, params)
            print(f"  val acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (F, k)
                best_weights = params

    print(f"Best config: F={best_cfg[0]}, k={best_cfg[1]}, val acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    X_full_f = normalize(X_bytes)
    final_params, _ = train_model(X_full_f, y, X_full_f, y, best_cfg[0], best_cfg[1], EPOCHS_FINAL, SEED)

    # Save weights
    F, k = best_cfg
    magic = 0x434E4E31  # 'CNN1'
    conv_w, conv_b, fc_w, fc_b = final_params
    header = struct.pack("<5i", magic, d, F, k, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], k = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || k <= 0 || k > d) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 20 + 4L * (F * k + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F * k;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[64];  // max length 64
    float max_vals[16];  // max F=16
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;

        // convolution + ReLU + maxpool per filter
        int T = d - k + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < k; kk++) sum += in_f[t + kk] * conv_w[f * k + kk];
                if (sum > maxv) maxv = sum;
            }
            max_vals[f] = maxv > 0 ? maxv : 0;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += max_vals[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```