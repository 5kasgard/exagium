```hypothesis
Family: label-cnn1d – a 1D convolutional network with shared byte embedding, one conv layer, global average pooling, and a linear head.
Why: The data are 64‑sample quantized sinusoids; anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a small 1D CNN can capture better than a position‑wise linear model. Shared embedding reduces parameters and exploits stationarity.
Failure signal: If dev accuracy does not exceed label‑linear, the anomalies are either not locally structured or the linear model already extracts sufficient statistics (e.g., mean/variance) from the per‑position embeddings.
```

```python
"""label-cnn1d: 1D CNN with shared embedding for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Architecture search space (tuned on last 20% of train.in)
CONFIGS = [
    (8, 3, 16),   # D, K, C_out
    (8, 5, 16),
    (16, 3, 16),
    (8, 3, 32),
]

MAGIC = 0x314E4E43  # "CNN1" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(D, K, C_out, C, rng):
    """Initialize all parameters with Xavier/He scaling."""
    # Embedding: 256 x D
    embed = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Conv1D: C_out x D x K
    fan_in = D * K
    conv_w = (rng.uniform(-1, 1, (C_out, D, K)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(C_out, np.float32)
    # FC: C x C_out
    fc_w = (rng.uniform(-1, 1, (C, C_out)) * math.sqrt(6.0 / C_out)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return [embed, conv_w, conv_b, fc_w, fc_b]


def forward(X, params, D, K, C_out):
    """X: (N, 64) uint8 -> logits (N, C), cache for backward."""
    embed, conv_w, conv_b, fc_w, fc_b = params
    N = X.shape[0]
    L = 64 - K + 1

    # Embedding lookup: (N, 64, D)
    emb_seq = embed[X]  # (N, 64, D)

    # im2col for convolution: (N, L, D*K)
    col = np.lib.stride_tricks.sliding_window_view(emb_seq, (K, D), axis=(1, 2))
    col = col.reshape(N, L, D * K)  # (N, L, D*K)

    # Conv: (N, L, C_out)
    conv_out = col @ conv_w.reshape(C_out, D * K).T + conv_b  # (N, L, C_out)
    relu_out = np.maximum(conv_out, 0.0)

    # Global average pooling: (N, C_out)
    pooled = relu_out.mean(axis=1)

    # FC: (N, C)
    logits = pooled @ fc_w.T + fc_b

    cache = (emb_seq, col, conv_out, relu_out, pooled)
    return logits, cache


def backward(X, y, cache, params, D, K, C_out, C, N_batch):
    """Compute gradients for all parameters."""
    embed, conv_w, conv_b, fc_w, fc_b = params
    emb_seq, col, conv_out, relu_out, pooled = cache
    N = X.shape[0]
    L = 64 - K + 1

    # Softmax + cross-entropy gradient
    logits = pooled @ fc_w.T + fc_b
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N  # (N, C)

    # FC gradients
    grad_fc_w = probs.T @ pooled  # (C, C_out)
    grad_fc_b = probs.sum(axis=0)  # (C,)

    # Backprop through pooling: (N, C_out)
    grad_pooled = probs @ fc_w  # (N, C_out)
    grad_relu = grad_pooled[:, None, :] / L  # (N, 1, C_out) broadcast to (N, L, C_out)

    # ReLU gradient
    grad_conv = grad_relu * (conv_out > 0)  # (N, L, C_out)

    # Conv gradients
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = grad_conv.sum(axis=(0, 1))  # (C_out,)
    # im2col transpose: col (N, L, D*K), grad_conv (N, L, C_out)
    # grad_conv_w[c] = sum_{n,l} grad_conv[n,l,c] * col[n,l]
    for c in range(C_out):
        grad_conv_w[c] = (grad_conv[:, :, c][:, :, None] * col).sum(axis=(0, 1)).reshape(D, K)
    # Add L2 regularization
    grad_conv_w += L2 * conv_w
    grad_fc_w += L2 * fc_w

    # Embedding gradients: need to scatter from col gradients
    grad_emb = np.zeros_like(embed)
    # grad_col = grad_conv @ conv_w_flat  (N, L, D*K)
    conv_w_flat = conv_w.reshape(C_out, D * K)  # (C_out, D*K)
    grad_col = grad_conv @ conv_w_flat  # (N, L, D*K)
    grad_col = grad_col.reshape(N, L, K, D)  # (N, L, K, D)
    # For each position in the window, accumulate into emb_seq positions
    # emb_seq indices: for sample n, time t, channel d -> grad_emb[X[n,t], d] += grad_col[n, l, k, d] where t = l+k
    # We'll use a loop over K (small) for simplicity and determinism.
    for k in range(K):
        # indices in emb_seq: time = l + k
        # grad_col[:, :, k, :] has shape (N, L, D)
        # corresponding X indices: X[:, l+k] -> (N, L)
        X_idx = X[:, k:k+L]  # (N, L)
        # For each d, we need to add grad_col[:,:,k,d] to grad_emb[X_idx, d]
        # We can do this with a loop over D (D <= 32) or use np.add.at.
        for d in range(D):
            np.add.at(grad_emb[:, d], X_idx, grad_col[:, :, k, d])
    grad_emb += L2 * embed

    return [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]


def train_loop(X_tr, y_tr, X_val, y_val, config, rng):
    """Train on X_tr, validate on X_val, return best validation accuracy and params."""
    D, K, C_out = config
    C = 2
    params = init_params(D, K, C_out, C, rng)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X_tr.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    best_acc = -1.0
    best_params = None

    for step in range(max_steps):
        # Shuffle once per epoch
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        batch_idx = order[(step % steps_per_epoch) * BATCH: (step % steps_per_epoch + 1) * BATCH]
        X_batch = X_tr[batch_idx]
        y_batch = y_tr[batch_idx]

        # Forward
        logits, cache = forward(X_batch, params, D, K, C_out)
        # Backward
        grads = backward(X_batch, y_batch, cache, params, D, K, C_out, C, len(batch_idx))

        # Adam update
        t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Periodic validation (every epoch)
        if (step + 1) % steps_per_epoch == 0:
            # Validate
            val_logits, _ = forward(X_val, params, D, K, C_out)
            val_pred = val_logits.argmax(axis=1)
            acc = (val_pred == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = [p.copy() for p in params]

    return best_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)
    best_config = None
    best_acc = -1.0
    best_params = None

    for config in CONFIGS:
        # Use a deterministic sub-seed for each config
        config_rng = np.random.default_rng(SEED + config[0] * 100 + config[1] * 10 + config[2])
        acc, params = train_loop(X_train, y_train, X_tune, y_tune, config, config_rng)
        if acc > best_acc:
            best_acc = acc
            best_config = config
            best_params = params

    # Retrain on full training set with best config
    D, K, C_out = best_config
    full_rng = np.random.default_rng(SEED + 999)
    _, final_params = train_loop(X, y, X_tune, y_tune, best_config, full_rng)

    # Pack weights
    embed, conv_w, conv_b, fc_w, fc_b = final_params
    header = struct.pack("<6i", MAGIC, 64, D, K, C_out, C)
    body = (
        embed.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: 1D CNN with shared embedding, one conv layer, global avg pool, linear.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C_out = hd[4], C = hd[5];
    if (d != 64 || C != 2 || D <= 0 || K <= 0 || C_out <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    int L = d - K + 1;

    long expected_floats = 256L*D + (long)C_out*D*K + C_out + (long)C*C_out + C;
    if (nw != 24 + 4*expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256L*D;
    const float *conv_b = conv_w + (long)C_out*D*K;
    const float *fc_w = conv_b + C_out;
    const float *fc_b = fc_w + (long)C*C_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(sizeof(float) * d * D);
    float *conv_out = malloc(sizeof(float) * L * C_out);
    float *pooled = malloc(sizeof(float) * C_out);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = embed + (long)xi[t] * D;
            float *dst = emb_seq + t * D;
            for (int j = 0; j < D; j++) dst[j] = e[j];
        }

        // Conv1D + ReLU
        for (int c = 0; c < C_out; c++) {
            const float *w = conv_w + ((long)c * D * K);
            float bias = conv_b[c];
            for (int l = 0; l < L; l++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    const float *inp = emb_seq + (l + kk) * D;
                    const float *kw = w + kk * D;
                    for (int j = 0; j < D; j++) sum += inp[j] * kw[j];
                }
                conv_out[l * C_out + c] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int c = 0; c < C_out; c++) {
            float sum = 0.0f;
            for (int l = 0; l < L; l++) sum += conv_out[l * C_out + c];
            pooled[c] = sum / L;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + (long)c * C_out;
            for (int j = 0; j < C_out; j++) sum += pooled[j] * w[j];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```