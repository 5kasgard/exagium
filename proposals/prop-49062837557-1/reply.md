```hypothesis
The label-cnn family uses a shared byte embedding, a 1D convolution over the 16-byte context, global max pooling, and a linear output layer. This architecture captures local n-gram patterns (like Kneser-Ney) while learning distributed representations that generalize better, potentially beating Kneser-Ney at lower CPU cost due to efficient convolution and pooling. If it fails to beat Kneser-Ney on dev accuracy, or if its inference cost exceeds label-kn, the hypothesis is disproven.
```

```python
"""label-cnn: shared embedding + 1D conv + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Hyperparameters (E, K, F) chosen on last 20% of train.in, then trained on all."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning
EMBED_DIMS = [16, 32, 64]
KERNEL_SIZES = [3, 5]
FILTERS = [32, 64, 128]

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
TUNE_EPOCHS = 20  # epochs for hyperparameter search


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, E, K, F, C, rng):
    """Initialize all parameters."""
    # embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # conv_weight: F x K x E
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear: F x C
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return [emb, conv_w, conv_b, lin_w, lin_b]


def forward(params, X, K, F, C):
    """X: (n, d) uint8. Returns logits (n, C), and intermediates for backward."""
    emb, conv_w, conv_b, lin_w, lin_b = params
    n, d = X.shape
    pad = (K - 1) // 2
    # Embedding lookup: (n, d, E)
    E = emb.shape[1]
    X_emb = emb[X]  # (n, d, E)
    # Pad: (n, d + 2*pad, E)
    X_pad = np.pad(X_emb, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    # Convolution: im2col for vectorization
    # We'll loop over positions for simplicity (d=16 small)
    conv_out = np.zeros((n, d, F), np.float32)
    for p in range(d):
        window = X_pad[:, p:p+K, :]  # (n, K, E)
        # (n, K, E) @ (F, K, E)^T -> (n, F)  but we need per filter
        # Actually: for each filter f: sum_{k,e} window[n,k,e] * conv_w[f,k,e]
        # Equivalent to: (window.reshape(n, K*E) @ conv_w.reshape(F, K*E).T) + conv_b
        conv_out[:, p, :] = window.reshape(n, -1) @ conv_w.reshape(F, -1).T + conv_b
    relu_out = np.maximum(conv_out, 0)
    # Global max pool over positions
    pool_out = np.max(relu_out, axis=1)  # (n, F)
    # Linear
    logits = pool_out @ lin_w + lin_b  # (n, C)
    return logits, (X_emb, X_pad, conv_out, relu_out, pool_out)


def backward(params, X, y, logits, intermediates, K, F, C):
    """Compute gradients for all params."""
    emb, conv_w, conv_b, lin_w, lin_b = params
    n, d = X.shape
    E = emb.shape[1]
    pad = (K - 1) // 2
    X_emb, X_pad, conv_out, relu_out, pool_out = intermediates

    # Softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    dlogits = probs / n  # (n, C)

    # Linear gradients
    dlin_w = pool_out.T @ dlogits + L2 * lin_w
    dlin_b = dlogits.sum(axis=0)

    # Pooling gradient: route to max positions
    dpool = dlogits @ lin_w.T  # (n, F)
    drelu = np.zeros_like(relu_out)
    for i in range(n):
        for f in range(F):
            # find first max position
            max_val = pool_out[i, f]
            # there could be multiple; take first
            pos = np.where(relu_out[i, :, f] == max_val)[0]
            if len(pos) > 0:
                drelu[i, pos[0], f] = dpool[i, f]

    # ReLU gradient
    dconv = drelu * (conv_out > 0)  # (n, d, F)

    # Convolution gradients
    dconv_w = np.zeros_like(conv_w)
    dconv_b = dconv.sum(axis=(0, 1))  # (F,)
    # For each position p, window X_pad[:, p:p+K, :] contributes to dconv[:, p, :]
    # We accumulate dconv_w[f, k, e] += sum_n dconv[n, p, f] * X_pad[n, p+k, e]
    # Vectorized: reshape dconv to (n*d, F), X_pad windows to (n*d, K*E)
    # But we need per-filter per-kernel gradients.
    # Since d=16 small, we can loop over p and k.
    for p in range(d):
        window = X_pad[:, p:p+K, :]  # (n, K, E)
        dp = dconv[:, p, :]  # (n, F)
        # dp[n, f] * window[n, k, e] -> accumulate to dconv_w[f, k, e]
        # We can do: dconv_w += np.einsum('nf,nke->fke', dp, window)
        # But einsum might be slow; we can reshape and matmul.
        # dp.T (F, n) @ window (n, K*E) -> (F, K*E)
        dconv_w += dp.T @ window.reshape(n, -1)
    dconv_w = dconv_w.reshape(F, K, E)

    # Embedding gradients: from X_pad back to X_emb (only positions 0..d-1 after padding)
    # dX_pad = dconv reshaped? Actually, dconv is gradient w.r.t conv_out, which came from window @ conv_w.
    # Gradient w.r.t window: dwindow = dconv[:, p, :] @ conv_w.reshape(F, K*E)  -> (n, K*E)
    # Then reshape to (n, K, E) and accumulate to dX_pad.
    dX_pad = np.zeros_like(X_pad)
    for p in range(d):
        dp = dconv[:, p, :]  # (n, F)
        dw = dp @ conv_w.reshape(F, -1)  # (n, K*E)
        dX_pad[:, p:p+K, :] += dw.reshape(n, K, E)
    # Remove padding: dX_emb = dX_pad[:, pad:pad+d, :]
    dX_emb = dX_pad[:, pad:pad+d, :]  # (n, d, E)
    # Embedding gradient: scatter-add dX_emb to demb
    demb = np.zeros_like(emb)
    np.add.at(demb, X, dX_emb)
    demb += L2 * emb

    return [demb, dconv_w, dconv_b, dlin_w, dlin_b]


def adam_step(params, grads, state, t, lr=LR):
    """Adam update in-place."""
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_model(X, y, d, C, E, K, F, epochs, rng):
    params = init_params(d, E, K, F, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, intermediates = forward(params, Xb, K, F, C)
            grads = backward(params, Xb, yb, logits, intermediates, K, F, C)
            t += 1
            adam_step(params, grads, state, t)
    return params


def evaluate(params, X, y, K, F, C):
    logits, _ = forward(params, X, K, F, C)
    return accuracy(logits, y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_start = int(0.8 * n)
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    best_acc = -1
    best_cfg = None
    best_params = None

    # Hyperparameter search
    for E in EMBED_DIMS:
        for K in KERNEL_SIZES:
            for F in FILTERS:
                rng = np.random.default_rng(SEED)
                params = train_model(X_train, y_train, d, C, E, K, F, TUNE_EPOCHS, rng)
                acc = evaluate(params, X_val, y_val, K, F, C)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (E, K, F)
                    best_params = params
                print(f"  E={E} K={K} F={F} val_acc={acc:.4f}", file=sys.stderr)

    print(f"Best config: E={best_cfg[0]} K={best_cfg[1]} F={best_cfg[2]} val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    E, K, F = best_cfg
    rng = np.random.default_rng(SEED)
    params = train_model(X, y, d, C, E, K, F, MAX_EPOCHS, rng)

    # Export weights
    emb, conv_w, conv_b, lin_w, lin_b = params
    magic = 0x434E4E31  # 'CNN1'
    # Header: magic, d, E, K, F, C (6 int32)
    header = struct.pack("<6i", magic, d, E, K, F, C)
    # Data: emb (256*E), conv_w (F*K*E), conv_b (F), lin_w (F*C), lin_b (C)
    data = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + data)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic(0x434E4E31), d, E, K, F, C (int32 each)
 * then float32 arrays: emb[256*E], conv_w[F*K*E], conv_b[F], lin_w[F*C], lin_b[C] */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 16 || C < 1 || C > 256 || E <= 0 || K <= 0 || F <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + (long)F * K * E + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    int pad = (K - 1) / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup for 16 positions
        // We'll compute convolution on the fly without storing full embedded sequence.
        // For each filter f, we compute max over positions of ReLU(conv_b[f] + sum_{k,e} emb[xi[p+k]][e] * conv_w[f,k,e])
        // Initialize pool with -inf
        for (int f = 0; f < F; f++) pool[f] = -INFINITY;

        for (int p = 0; p < d; p++) {
            // For each filter, compute conv at position p
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - pad;
                    unsigned char byte = (idx >= 0 && idx < d) ? xi[idx] : 0;
                    const float *emb_vec = emb + (long)byte * E;
                    const float *w_vec = conv_w + ((long)f * K + kk) * E;
                    for (int e = 0; e < E; e++) sum += emb_vec[e] * w_vec[e];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > pool[f]) pool[f] = relu;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[(long)f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```