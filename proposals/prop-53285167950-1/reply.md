```hypothesis
The anomaly task contains local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model cannot capture efficiently. A tiny 1D convolutional network with global max pooling detects these translation-invariant anomalies using few parameters. It should surpass label-linear accuracy while keeping inference cost low due to small filter count and kernel size.
```

```python
"""label-conv1d: tiny 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-scoring -> Conv1D (F filters, kernel k, ReLU) -> global max pool -> Linear (C classes).
Hyperparameters tuned on last 20% of train.in (validation), then retrained on all train.
Exported binary format: magic 'CONV', version, d, k, F, pool, C, mean[d], std[d], conv_w[F][k], conv_b[F], fc_w[F][C], fc_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = {
    'F': [4, 8, 16],
    'k': [3, 5],
    'lr': [1e-3, 3e-3],
    'epochs': 30,
    'batch': 64,
    'l2': 1e-4,
}
VAL_FRACTION = 0.2  # last 20%


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad, probs


def conv_forward(X, W, b):  # X: (n, d), W: (F, k), b: (F,) -> (n, F, d-k+1)
    n, d = X.shape
    F, k = W.shape
    out_len = d - k + 1
    out = np.zeros((n, F, out_len), dtype=np.float32)
    for f in range(F):
        for t in range(out_len):
            out[:, f, t] = X[:, t:t+k] @ W[f] + b[f]
    return out


def conv_backward(dout, X, W):  # dout: (n, F, L), X: (n, d) -> dW (F,k), db (F,), dX (n,d)
    n, d = X.shape
    F, k = W.shape
    L = dout.shape[2]
    dW = np.zeros((F, k), dtype=np.float32)
    db = np.zeros(F, dtype=np.float32)
    dX = np.zeros((n, d), dtype=np.float32)
    for f in range(F):
        for t in range(L):
            dW[f] += (dout[:, f, t][:, None] * X[:, t:t+k]).sum(axis=0)
            db[f] += dout[:, f, t].sum()
            dX[:, t:t+k] += dout[:, f, t][:, None] * W[f]
    return dW, db, dX


def train_model(X, y, val_X, val_y, cfg, rng):
    n, d = X.shape
    F, k, lr, epochs, batch, l2 = cfg['F'], cfg['k'], cfg['lr'], cfg['epochs'], cfg['batch'], cfg['l2']
    C = 2
    # init
    W = rng.normal(0, math.sqrt(2.0 / k), (F, k)).astype(np.float32)
    b = np.zeros(F, np.float32)
    fc_W = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    # Adam state
    params = [W, b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # forward
            conv_out = conv_forward(xb, W, b)          # (b, F, L)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=2)            # (b, F)
            logits = pool_out @ fc_W + fc_b            # (b, C)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)
            # backward
            grad_fc_W = pool_out.T @ grad_logits + l2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_W.T           # (b, F)
            grad_relu = grad_pool[:, :, None] * (conv_out > 0)  # (b, F, L)
            grad_W, grad_b, _ = conv_backward(grad_relu, xb, W)
            grad_W += l2 * W
            grads = [grad_W, grad_b, grad_fc_W, grad_fc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validation
        conv_out = conv_forward(val_X, W, b)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=2)
        logits = pool_out @ fc_W + fc_b
        pred = logits.argmax(axis=1)
        val_acc = (pred == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n_total = X_bytes.shape[0]
    val_size = int(n_total * VAL_FRACTION)
    train_size = n_total - val_size
    # split
    X_train_bytes, X_val_bytes = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    # normalize on train split
    X_train = X_train_bytes.astype(np.float32)
    X_val = X_val_bytes.astype(np.float32)
    X_train, mean, std = normalize(X_train)
    X_val, _, _ = normalize(X_val, mean, std)
    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_acc = -1
    best_params = None
    for F in GRID['F']:
        for k in GRID['k']:
            for lr in GRID['lr']:
                cfg = {'F': F, 'k': k, 'lr': lr, 'epochs': GRID['epochs'], 'batch': GRID['batch'], 'l2': GRID['l2']}
                params, val_acc = train_model(X_train, y_train, X_val, y_val, cfg, rng)
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_cfg = cfg
                    best_params = params
    # retrain on full data with best config
    X_full = X_bytes.astype(np.float32)
    X_full, mean_full, std_full = normalize(X_full)
    rng = np.random.default_rng(SEED)
    final_params, _ = train_model(X_full, y, X_full, y, best_cfg, rng)  # use same data for val (no early stopping needed)
    W, b, fc_W, fc_b = final_params
    # export
    magic = 0x434F4E56  # 'CONV'
    version = 1
    pool = 0  # max
    header = struct.pack("<7I", magic, version, d, best_cfg['k'], best_cfg['F'], pool, C)
    body = (
        mean_full.astype("<f4").tobytes() +
        std_full.astype("<f4").tobytes() +
        W.astype("<f4").tobytes() +
        b.astype("<f4").tobytes() +
        fc_W.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1).
 * Weight format: magic 'CONV'(0x434F4E56), version, d, k, F, pool, C,
 *   mean[d], std[d], conv_w[F][k], conv_b[F], fc_w[F][C], fc_b[C] (all float32 LE). */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t version = hd[1], d = hd[2], k = hd[3], F = hd[4], pool = hd[5], C = hd[6];
    if (version != 1 || C != 2 || d != 64 || k < 1 || k > d || F < 1 || F > 64) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    size_t expected = 28 + 4*(d + d + F*k + F + F*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    float *fp = (float*)(wb + 28);
    float *mean = fp; fp += d;
    float *std  = fp; fp += d;
    float *conv_w = fp; fp += F * k;
    float *conv_b = fp; fp += F;
    float *fc_w   = fp; fp += F * C;
    float *fc_b   = fp;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * (d - k + 1) * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, rec_len, d); return 3; }
        for (uint32_t j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        int L = d - k + 1;
        for (uint32_t f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < L; t++) {
                float sum = conv_b[f];
                for (uint32_t kk = 0; kk < k; kk++) sum += norm[t+kk] * conv_w[f*k + kk];
                float relu = sum > 0 ? sum : 0;
                if (relu > maxv) maxv = relu;
            }
            pool_out[f] = maxv;
        }
        for (uint32_t c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (uint32_t f = 0; f < F; f++) sum += pool_out[f] * fc_w[f*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```