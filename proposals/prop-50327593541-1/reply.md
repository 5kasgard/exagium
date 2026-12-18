```hypothesis
We propose a 1D CNN family (label-cnn1d) with one convolutional layer (8 filters, kernel 5), global average pooling, and a linear classifier. The convolution captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses, while the global pooling and tiny fully-connected layer keep parameters under 1 kB and inference at a few hundred cycles per item. If dev accuracy does not exceed label-linear by at least 1 %, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1D(8 filters, kernel=5, padding=same) -> ReLU
-> GlobalAveragePooling -> Linear(2) -> Softmax.
Training: Adam (lr=1e-3, L2=1e-4), batch=64, max 200 epochs with early stopping on
last 20% of train.in (validation split), then retrain on all data for the best epoch count.
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights layout (little-endian):
  int32 magic=0x434E4E31 ('CNN1'), input_len=64, n_filters=8, kernel=5, n_classes=2
  float32 mean[64], std[64]
  float32 conv_w[8][5], conv_b[8]
  float32 fc_w[8][2], fc_b[2]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 20
N_FILTERS = 8
KERNEL = 5
N_CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_per_pos(X):
    """X: (n, 64) uint8 -> returns (X_norm, mean, std) float32"""
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std
    return Xn.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)

def conv1d_forward(x, w, b):
    """x: (batch, 64), w: (8,5), b: (8,) -> out: (batch, 64, 8)"""
    batch, L = x.shape
    F, K = w.shape
    assert K == 5
    pad = K // 2
    out = np.zeros((batch, L, F), dtype=np.float32)
    for f in range(F):
        for t in range(L):
            s = b[f]
            for k in range(K):
                idx = t - pad + k
                if 0 <= idx < L:
                    s += x[:, idx] * w[f, k]
            out[:, t, f] = s
    return out

def conv1d_backward(x, w, b, grad_out):
    """grad_out: (batch, 64, 8) -> returns grad_x, grad_w, grad_b"""
    batch, L = x.shape
    F, K = w.shape
    pad = K // 2
    grad_x = np.zeros_like(x)
    grad_w = np.zeros_like(w)
    grad_b = np.zeros_like(b)
    for f in range(F):
        grad_b[f] = grad_out[:, :, f].sum()
        for t in range(L):
            g = grad_out[:, t, f]
            for k in range(K):
                idx = t - pad + k
                if 0 <= idx < L:
                    grad_w[f, k] += (x[:, idx] * g).sum()
                    grad_x[:, idx] += w[f, k] * g
    return grad_x, grad_w, grad_b

def relu_forward(x):
    return np.maximum(x, 0), x

def relu_backward(grad_out, x):
    return grad_out * (x > 0)

def gap_forward(x):
    """x: (batch, 64, 8) -> (batch, 8)"""
    return x.mean(axis=1), x

def gap_backward(grad_out, x):
    batch, L, F = x.shape
    return np.broadcast_to(grad_out[:, None, :] / L, (batch, L, F))

def linear_forward(x, w, b):
    """x: (batch, 8), w: (8,2), b: (2,) -> (batch, 2)"""
    return x @ w + b, x

def linear_backward(grad_out, x, w):
    grad_x = grad_out @ w.T
    grad_w = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_w, grad_b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad, probs

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_epoch(X, y, params, opt_state, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        x, yy = X[idx], y[idx]
        # forward
        c1, c1_cache = conv1d_forward(x, params[0], params[1])
        r1, r1_cache = relu_forward(c1)
        g1, g1_cache = gap_forward(r1)
        logits, l_cache = linear_forward(g1, params[2], params[3])
        loss, grad, _ = softmax_cross_entropy(logits, yy)
        total_loss += loss * len(yy)
        # backward
        grad = softmax_cross_entropy(logits, yy)[1]
        grad, gw3, gb3 = linear_backward(grad, l_cache, params[2])
        grad = gap_backward(grad, g1_cache)
        grad = relu_backward(grad, r1_cache)
        grad, gw0, gb0 = conv1d_backward(c1_cache, params[0], params[1], grad)
        # L2 regularization
        gw0 += L2 * params[0]
        gw3 += L2 * params[2]
        # Adam update
        grads = [gw0, gb0, gw3, gb3]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = opt_state[i]
            m = 0.9 * m + 0.1 * gr
            v = 0.999 * v + 0.001 * gr * gr
            opt_state[i] = (m, v)
            t = opt_state[4][0] + 1
            opt_state[4] = (t,)
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return total_loss / n

def evaluate(X, y, params):
    c1 = conv1d_forward(X, params[0], params[1])[0]
    r1 = relu_forward(c1)[0]
    g1 = gap_forward(r1)[0]
    logits = linear_forward(g1, params[2], params[3])[0]
    return accuracy(logits, y), logits

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    # normalization on full training set (will be recomputed on full set later)
    Xn, mean, std = zscore_per_pos(X)
    # split for validation
    X_tr, X_val = Xn[:val_split], Xn[val_split:]
    y_tr, y_val = y[:val_split], y[val_split:]
    # initialize parameters
    params = [
        (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32),  # conv_w
        np.zeros(N_FILTERS, np.float32),                                                          # conv_b
        (rng.uniform(-1, 1, (N_FILTERS, N_CLASSES)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32),  # fc_w
        np.zeros(N_CLASSES, np.float32),                                                          # fc_b
    ]
    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params] + [(0,)]
    best_val = 0.0
    best_epoch = 0
    best_params = None
    patience = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_epoch(X_tr, y_tr, params, opt_state, rng)
        val_acc, _ = evaluate(X_val, y_val, params)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    # retrain on full data for best_epoch epochs
    Xn_full, mean_full, std_full = zscore_per_pos(X)
    params = [
        (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32),
        np.zeros(N_FILTERS, np.float32),
        (rng.uniform(-1, 1, (N_FILTERS, N_CLASSES)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32),
        np.zeros(N_CLASSES, np.float32),
    ]
    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params] + [(0,)]
    for epoch in range(1, best_epoch + 1):
        train_epoch(Xn_full, y, params, opt_state, rng)
    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, X.shape[1], N_FILTERS, KERNEL, N_CLASSES)
    body = (
        mean_full.tobytes() +
        std_full.tobytes() +
        params[0].tobytes() +
        params[1].tobytes() +
        params[2].tobytes() +
        params[3].tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights layout (little-endian):
 *   int32 magic=0x434E4E31, input_len=64, n_filters=8, kernel=5, n_classes=2
 *   float32 mean[64], std[64]
 *   float32 conv_w[8][5], conv_b[8]
 *   float32 fc_w[8][2], fc_b[2]
 */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int input_len = hdr[1], n_filters = hdr[2], kernel = hdr[3], n_classes = hdr[4];
    if (input_len != 64 || n_filters != 8 || kernel != 5 || n_classes != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    long expected = 20 + (64+64+8*5+8+8*2+2) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    float *p = (float *)(hdr + 5);
    float *mean = p; p += 64;
    float *std = p; p += 64;
    float *conv_w = p; p += 8*5;
    float *conv_b = p; p += 8;
    float *fc_w = p; p += 8*2;
    float *fc_b = p; p += 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm_in[64];
    float conv_out[64];  // reused per filter
    float pooled[8];
    float scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != input_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, input_len); return 3; }
        // normalize
        for (int j = 0; j < input_len; j++) {
            norm_in[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv + ReLU + global average pooling
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < input_len; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = t - 2 + kk;
                    if (idx >= 0 && idx < input_len) {
                        acc += norm_in[idx] * conv_w[f * kernel + kk];
                    }
                }
                if (acc > 0) sum += acc;
            }
            pooled[f] = sum / input_len;
        }
        // linear
        for (int c = 0; c < n_classes; c++) {
            scores[c] = fc_b[c];
            for (int f = 0; f < n_filters; f++) {
                scores[c] += pooled[f] * fc_w[f * n_classes + c];
            }
        }
        // argmax
        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```