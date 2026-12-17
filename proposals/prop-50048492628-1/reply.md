```hypothesis
The anomaly task requires detecting local temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A linear model on per-sample features cannot capture interactions between adjacent samples. A small 1D convolutional network with shared byte embeddings can learn local motifs with few parameters (≈3k floats), improving accuracy while keeping inference fast (≈10k FLOPs/item). If dev accuracy does not exceed label-linear by ≥1%, the added complexity is not justified.
```

```python
"""label-conv1d: 1D convolutional net for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED = 1
# Hyperparameter grid (searched on validation split)
GRID = {
    'lr': [1e-3, 3e-3],
    'emb_dim': [4, 8],
    'num_filters': [8, 16],
    'batch_size': [64],
    'epochs': [30, 50],
    'kernel_size': [3],
    'l2': [1e-4],
}
VALID_FRAC = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, emb_dim, num_filters, kernel_size, C, rng):
    # He initialization for embeddings and conv, Xavier for fc
    emb = rng.normal(0, math.sqrt(2.0 / 256), (256, emb_dim)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (kernel_size * emb_dim)),
                        (num_filters, kernel_size, emb_dim)).astype(np.float32)
    conv_b = np.zeros(num_filters, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / num_filters), (num_filters, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return [emb, conv_w, conv_b, fc_w, fc_b]

def forward(params, X, kernel_size):
    emb, conv_w, conv_b, fc_w, fc_b = params
    # X: (N, d) uint8
    N, d = X.shape
    # Embedding lookup: (N, d, emb_dim)
    E = emb[X]  # fancy indexing
    # Pad for same convolution
    pad = kernel_size // 2
    E_pad = np.pad(E, ((0,0), (pad,pad), (0,0)), mode='constant')
    # Sliding windows: (N, d, kernel_size, emb_dim)
    windows = sliding_window_view(E_pad, (kernel_size, emb_dim), axis=(1,2))
    windows = windows.reshape(N, d, kernel_size, emb_dim)
    # Convolution: (N, d, num_filters)
    conv_out = np.einsum('ndke,fke->ndf', windows, conv_w) + conv_b
    # ReLU
    conv_out = np.maximum(conv_out, 0)
    # Global max pooling over time: (N, num_filters)
    pool_out = np.max(conv_out, axis=1)
    # Linear
    logits = pool_out @ fc_w + fc_b
    return logits, pool_out, conv_out, windows, E

def loss_and_grad(params, X, y, kernel_size, l2):
    N = X.shape[0]
    logits, pool_out, conv_out, windows, E = forward(params, X, kernel_size)
    # Softmax cross-entropy
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # L2 regularization
    for p in params:
        loss += 0.5 * l2 * np.sum(p * p)
    # Gradient on logits
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # Backprop through linear
    emb, conv_w, conv_b, fc_w, fc_b = params
    dfc_w = pool_out.T @ dlogits + l2 * fc_w
    dfc_b = dlogits.sum(axis=0)
    dpool = dlogits @ fc_w.T  # (N, num_filters)
    # Backprop through max pooling
    # pool_out = max(conv_out, axis=1)
    dconv = np.zeros_like(conv_out)
    # For each sample and filter, find max positions
    max_idx = np.argmax(conv_out, axis=1)  # (N, num_filters)
    for n in range(N):
        for f in range(conv_out.shape[2]):
            dconv[n, max_idx[n, f], f] = dpool[n, f]
    # Backprop through ReLU
    dconv[conv_out <= 0] = 0
    # Backprop through convolution
    # conv_out[n, t, f] = sum_{k,e} windows[n, t, k, e] * conv_w[f, k, e] + conv_b[f]
    dconv_w = np.einsum('ntf,ntke->fke', dconv, windows) + l2 * conv_w
    dconv_b = dconv.sum(axis=(0,1))
    # Backprop to windows
    dwindows = np.einsum('ntf,fke->ntke', dconv, conv_w)
    # Backprop to padded embeddings
    dE_pad = np.zeros_like(np.pad(E, ((0,0),(kernel_size//2,kernel_size//2),(0,0)), mode='constant'))
    # Each window contributes to dwindows at its position
    # windows[n, t, k, e] = E_pad[n, t+k, e]
    for n in range(N):
        for t in range(E.shape[1]):
            for k in range(kernel_size):
                dE_pad[n, t+k] += dwindows[n, t, k]
    pad = kernel_size // 2
    dE = dE_pad[:, pad:pad+E.shape[1], :]
    # Backprop to embedding table
    demb = np.zeros_like(emb)
    np.add.at(demb, X, dE)
    demb += l2 * emb
    return loss, [demb, dconv_w, dconv_b, dfc_w, dfc_b]

def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state

def train_model(X, y, config, rng):
    d = X.shape[1]
    C = len(np.unique(y))
    params = init_params(d, config['emb_dim'], config['num_filters'],
                         config['kernel_size'], C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    N = X.shape[0]
    batch_size = config['batch_size']
    t = 0
    for epoch in range(config['epochs']):
        order = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = order[s:s+batch_size]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(params, Xb, yb, config['kernel_size'], config['l2'])
            t += 1
            params, state = adam_step(params, grads, state, t, config['lr'])
    return params

def eval_accuracy(params, X, y, kernel_size):
    logits, _, _, _, _ = forward(params, X, kernel_size)
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def pack_weights(params, d, kernel_size):
    emb, conv_w, conv_b, fc_w, fc_b = params
    # Magic: 0x434E5631 ("CNV1")
    header = struct.pack("<4i", 0x434E5631, d, emb.shape[1], conv_w.shape[0], kernel_size, fc_w.shape[1])
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    return header + body

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Split: last 20% for validation
    n = X.shape[0]
    val_start = int(n * (1 - VALID_FRAC))
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_config = None
    # Grid search
    for lr in GRID['lr']:
        for emb_dim in GRID['emb_dim']:
            for num_filters in GRID['num_filters']:
                for batch_size in GRID['batch_size']:
                    for epochs in GRID['epochs']:
                        for kernel_size in GRID['kernel_size']:
                            for l2 in GRID['l2']:
                                config = dict(lr=lr, emb_dim=emb_dim, num_filters=num_filters,
                                              batch_size=batch_size, epochs=epochs,
                                              kernel_size=kernel_size, l2=l2)
                                # Train on train split
                                params = train_model(X_train, y_train, config, rng)
                                acc = eval_accuracy(params, X_val, y_val, kernel_size)
                                if acc > best_acc:
                                    best_acc = acc
                                    best_params = params
                                    best_config = config
    # Retrain on full data with best config
    rng_full = np.random.default_rng(SEED)
    final_params = train_model(X, y, best_config, rng_full)
    # Write weights
    out = pack_weights(final_params, d, best_config['kernel_size'])
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class index (0 or 1). */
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
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434E5631) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hdr[1];           // input length (64)
    int emb_dim = hdr[2];     // embedding dimension
    int num_filters = hdr[3]; // number of conv filters
    int kernel_size = hdr[4]; // kernel size (3)
    int C = hdr[5];           // num classes (2)
    if (C < 1 || C > 256 || kernel_size != 3) { fprintf(stderr, "bad weights: invalid dims\n"); return 3; }
    int pad = kernel_size / 2;
    // Expected weight size:
    // emb: 256 * emb_dim
    // conv_w: num_filters * kernel_size * emb_dim
    // conv_b: num_filters
    // fc_w: num_filters * C
    // fc_b: C
    long expected = 24 +
        256L * emb_dim * 4 +
        (long)num_filters * kernel_size * emb_dim * 4 +
        num_filters * 4 +
        (long)num_filters * C * 4 +
        C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights: size mismatch %ld vs %ld\n", nw, expected); return 3; }
    const float *ptr = (const float *)(wb + 24);
    const float *emb = ptr; ptr += 256 * emb_dim;
    const float *conv_w = ptr; ptr += num_filters * kernel_size * emb_dim;
    const float *conv_b = ptr; ptr += num_filters;
    const float *fc_w = ptr; ptr += num_filters * C;
    const float *fc_b = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate buffers
    float *E = malloc(sizeof(float) * d * emb_dim);            // embedded input (d, emb_dim)
    float *E_pad = malloc(sizeof(float) * (d + 2*pad) * emb_dim); // padded
    float *conv_out = malloc(sizeof(float) * d * num_filters); // conv output (d, num_filters)
    float *pool_out = malloc(sizeof(float) * num_filters);     // max pooled
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * emb_dim;
            memcpy(E + t * emb_dim, e, emb_dim * sizeof(float));
        }
        // Pad with zeros
        memset(E_pad, 0, (d + 2*pad) * emb_dim * sizeof(float));
        memcpy(E_pad + pad * emb_dim, E, d * emb_dim * sizeof(float));
        // Convolution + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < num_filters; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    const float *w = conv_w + (f * kernel_size + kk) * emb_dim;
                    const float *inp = E_pad + (t + kk) * emb_dim;
                    for (int e = 0; e < emb_dim; e++) {
                        sum += inp[e] * w[e];
                    }
                }
                conv_out[t * num_filters + f] = sum > 0 ? sum : 0;
            }
        }
        // Global max pooling over time
        for (int f = 0; f < num_filters; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * num_filters + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```