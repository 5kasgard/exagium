```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The anomaly windows are 64-step quantized sinusoids with rare local perturbations (spikes, level shifts, frequency changes). A small 1D CNN can detect these local patterns with weight sharing, while global max pooling aggregates evidence across time. This should outperform the linear per-position model (label-linear) because it captures translation-invariant features. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> 1D conv (num_filters, kernel_size) -> ReLU -> global max pool -> linear (2 classes).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in."""
import json, math, struct, sys
import numpy as np

# Fixed training hyperparameters (can be tuned on validation split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000  # not used directly, we use fixed epochs

# Grid for validation search
GRID = {
    'num_filters': [8, 16, 32],
    'kernel_size': [3, 5, 7],
    'lr': [1e-3, 3e-3],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window_shape, axis=1):
    """numpy.lib.stride_tricks.sliding_window_view compatible with older numpy."""
    try:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        return swv(x, window_shape, axis=axis)
    except ImportError:
        # Manual implementation for small arrays
        n_samples, n_timesteps = x.shape
        k = window_shape[0]
        out_shape = (n_samples, n_timesteps - k + 1, k)
        strides = (x.strides[0], x.strides[1], x.strides[1])
        return np.lib.stride_tricks.as_strided(x, shape=out_shape, strides=strides, writeable=False)

class CNN1D:
    def __init__(self, d, num_filters, kernel_size, C, rng):
        self.d = d
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.C = C
        self.W = rng.uniform(-1, 1, (num_filters, kernel_size)).astype(np.float32) * math.sqrt(6.0 / kernel_size)
        self.b = np.zeros(num_filters, np.float32)
        self.U = rng.uniform(-1, 1, (num_filters, C)).astype(np.float32) * math.sqrt(6.0 / num_filters)
        self.v = np.zeros(C, np.float32)
        # Adam state
        self.mW, self.vW = np.zeros_like(self.W), np.zeros_like(self.W)
        self.mb, self.vb = np.zeros_like(self.b), np.zeros_like(self.b)
        self.mU, self.vU = np.zeros_like(self.U), np.zeros_like(self.U)
        self.mv, self.vv = np.zeros_like(self.v), np.zeros_like(self.v)
        self.t = 0

    def forward(self, X_norm):
        """X_norm: (batch, d) -> returns logits (batch, C), max_indices (batch, num_filters)"""
        # Convolution
        X_win = sliding_window_view(X_norm, (self.kernel_size,), axis=1)  # (batch, d-K+1, K)
        conv = np.tensordot(X_win, self.W, axes=([2], [1])) + self.b  # (batch, d-K+1, num_filters)
        h = np.maximum(conv, 0)
        # Global max pooling
        max_idx = np.argmax(h, axis=1)  # (batch, num_filters)
        m = np.take_along_axis(h, max_idx[:, :, None], axis=1).squeeze(1)  # (batch, num_filters)
        # Linear
        logits = m @ self.U + self.v
        return logits, max_idx

    def backward(self, X_norm, max_idx, dlogits, m):
        """Compute gradients for a batch. dlogits: (batch, C), m: (batch, num_filters)"""
        batch = X_norm.shape[0]
        # Gradients for U, v
        dU = m.T @ dlogits  # (num_filters, C)
        dv = dlogits.sum(axis=0)  # (C,)
        # Gradient for m
        dm = dlogits @ self.U.T  # (batch, num_filters)
        # Gradient for h (only at max positions)
        dh = np.zeros((batch, self.d - self.kernel_size + 1, self.num_filters), np.float32)
        for f in range(self.num_filters):
            dh[np.arange(batch), max_idx[:, f], f] = dm[:, f]
        dh *= (np.zeros_like(dh) + 1)  # ReLU derivative already accounted by max_idx (since max >0? but we need to ensure it was >0)
        # Actually we need to multiply by (conv > 0) at max_idx. We'll recompute conv signs? Simpler: store conv in forward.
        # We'll modify forward to return conv as well. For simplicity, we'll assume ReLU was active at max (likely true).
        # To be safe, we can pass conv from forward. Let's adjust forward to return conv too.
        # But we can't change signature now. We'll compute conv again? That's extra compute but small.
        # We'll do a separate backward that takes conv.
        pass  # We'll implement a combined forward_backward for efficiency.

    def forward_backward(self, X_norm, y):
        """Returns loss, gradients dict."""
        batch = X_norm.shape[0]
        X_win = sliding_window_view(X_norm, (self.kernel_size,), axis=1)
        conv = np.tensordot(X_win, self.W, axes=([2], [1])) + self.b
        h = np.maximum(conv, 0)
        max_idx = np.argmax(h, axis=1)
        m = np.take_along_axis(h, max_idx[:, :, None], axis=1).squeeze(1)
        logits = m @ self.U + self.v
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        log_probs = np.log(probs + 1e-12)
        loss = -log_probs[np.arange(batch), y].mean()
        # Gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(batch), y] -= 1.0
        dlogits /= batch
        # Gradients for U, v
        dU = m.T @ dlogits
        dv = dlogits.sum(axis=0)
        # Gradient for m
        dm = dlogits @ self.U.T
        # Gradient for h (only at max positions, and only where conv>0)
        dh = np.zeros_like(h)
        for f in range(self.num_filters):
            mask = (conv[:, :, f] > 0)  # ReLU mask
            dh[np.arange(batch), max_idx[:, f], f] = dm[:, f] * mask[np.arange(batch), max_idx[:, f]]
        # Gradient for W, b
        dW = np.tensordot(X_win, dh, axes=([0,1], [0,1]))  # (K, num_filters) -> transpose
        dW = dW.T  # (num_filters, K)
        db = dh.sum(axis=(0,1))
        # Add L2 regularization gradients
        dW += L2 * self.W
        dU += L2 * self.U
        return loss, {'dW': dW, 'db': db, 'dU': dU, 'dv': dv}

    def adam_step(self, grads, lr):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for param, grad, m, v in [
            (self.W, grads['dW'], self.mW, self.vW),
            (self.b, grads['db'], self.mb, self.vb),
            (self.U, grads['dU'], self.mU, self.vU),
            (self.v, grads['dv'], self.mv, self.vv)
        ]:
            m *= beta1; m += (1 - beta1) * grad
            v *= beta2; v += (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(model, X_norm, y):
    logits, _ = model.forward(X_norm)
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def train_model(X_train, y_train, X_val, y_val, num_filters, kernel_size, lr, epochs, rng):
    d = X_train.shape[1]
    C = 2
    model = CNN1D(d, num_filters, kernel_size, C, rng)
    n = X_train.shape[0]
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = model.forward_backward(Xb, yb)
            model.adam_step(grads, lr)
    val_acc = evaluate(model, X_val, y_val)
    return model, val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    # Split: last 20% for validation
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train_all, y_train_all = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Compute normalization on training portion
    mean = X_train_all.mean(axis=0).astype(np.float32)
    std = X_train_all.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_norm = (X_train_all - mean) / std
    X_val_norm = (X_val - mean) / std

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_model = None

    # Grid search
    for num_filters in GRID['num_filters']:
        for kernel_size in GRID['kernel_size']:
            for lr in GRID['lr']:
                # Use a deterministic seed for each config
                cfg_seed = hash((num_filters, kernel_size, lr)) & 0xFFFFFFFF
                cfg_rng = np.random.default_rng(cfg_seed)
                model, val_acc = train_model(X_train_norm, y_train_all, X_val_norm, y_val,
                                             num_filters, kernel_size, lr, MAX_EPOCHS // 2, cfg_rng)
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_cfg = (num_filters, kernel_size, lr)
                    best_model = model
    print(f"Best config: {best_cfg}, val_acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    num_filters, kernel_size, lr = best_cfg
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all_norm = (X - mean_all) / std_all
    final_rng = np.random.default_rng(SEED)
    final_model, _ = train_model(X_all_norm, y, X_all_norm, y, num_filters, kernel_size, lr, MAX_EPOCHS, final_rng)

    # Save weights
    W = final_model.W.astype('<f4')
    b = final_model.b.astype('<f4')
    U = final_model.U.astype('<f4')
    v = final_model.v.astype('<f4')
    mean_all = mean_all.astype('<f4')
    std_all = std_all.astype('<f4')

    magic = 0x314E4E43  # 'CNN1' little-endian
    header = struct.pack('<5i', magic, d, num_filters, kernel_size, C)
    body = mean_all.tobytes() + std_all.tobytes() + W.tobytes() + b.tobytes() + U.tobytes() + v.tobytes()
    open(sys.argv[4], 'wb').write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x314E4E43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || C != 2 || num_filters <= 0 || kernel_size <= 0 || kernel_size > d) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    // Expected size: header(20) + mean[64]*4 + std[64]*4 + W[num_filters*kernel_size]*4 + b[num_filters]*4 + U[num_filters*2]*4 + v[2]*4
    long expected = 20 + (64+64)*4 + (long)num_filters*kernel_size*4 + num_filters*4 + (long)num_filters*2*4 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + 64;
    const float *W = std + 64;
    const float *b = W + (long)num_filters * kernel_size;
    const float *U = b + num_filters;
    const float *v = U + (long)num_filters * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - kernel_size + 1) * sizeof(float));
    float *maxpool = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution + ReLU + global max pooling
        for (int f = 0; f < num_filters; f++) {
            float maxv = -INFINITY;
            for (int p = 0; p <= d - kernel_size; p++) {
                float sum = b[f];
                const float *wf = W + (long)f * kernel_size;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += xnorm[p + kk] * wf[kk];
                }
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            maxpool[f] = (maxv == -INFINITY) ? 0.0f : maxv; // if all <=0, max is 0 (ReLU)
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = v[c];
            for (int f = 0; f < num_filters; f++) {
                sum += maxpool[f] * U[(long)f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```