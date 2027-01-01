```hypothesis
Family: anomconv – a tiny 1D CNN with per-byte embedding, valid convolution, global max pooling, and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a few learned filters of width 5 can detect them better than a linear model, while max pooling gives translation invariance. The model has ~2k parameters and ~3k multiply-adds per item, far cheaper than the 0.9880 baseline.
Failure signal: dev accuracy ≤ 0.974 (label-linear +0.5%).
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split offline)
SEED = 2027
LR = 1e-3
BATCH = 64
EPOCHS = 200
EMB_DIM = 1
N_FILTERS = 16
KERNEL_SIZE = 5
L2 = 1e-5
VAL_SPLIT = 0.2  # last 20% for validation (card's tuning split)

MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Split: first 80% train, last 20% validation (card order)
    val_size = int(N * VAL_SPLIT)
    train_size = N - val_size
    X_tr, y_tr = X_bytes[:train_size], y[:train_size]
    X_val, y_val = X_bytes[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Parameters
    # embedding: 256 x EMB_DIM
    emb = rng.normal(0, 0.01, (256, EMB_DIM)).astype(np.float32)
    # conv_weight: N_FILTERS x KERNEL_SIZE x EMB_DIM
    conv_w = rng.normal(0, math.sqrt(2.0 / (KERNEL_SIZE * EMB_DIM)), (N_FILTERS, KERNEL_SIZE, EMB_DIM)).astype(np.float32)
    # linear: N_FILTERS x C
    lin_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb, training=True):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # Embedding lookup
        X_emb = emb[Xb]  # (B, d, E)
        # Valid convolution: output length L = d - K + 1
        L = d - KERNEL_SIZE + 1
        conv_out = np.zeros((B, N_FILTERS, L), dtype=np.float32)
        # For each filter
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += X_emb[:, k:k+L, :] @ conv_w[f, k, :].T  # (B, L)
        # Global max pooling over time
        pool_out = np.max(conv_out, axis=2)  # (B, N_FILTERS)
        # Argmax indices for backward (only needed if training)
        pool_idx = np.argmax(conv_out, axis=2) if training else None
        # Linear
        scores = pool_out @ lin_w + lin_b  # (B, C)
        return scores, (X_emb, conv_out, pool_out, pool_idx) if training else None

    def loss_grad(scores, yb):
        # Softmax cross-entropy gradient
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)  # (B, C)

    def backward(grad_scores, cache):
        X_emb, conv_out, pool_out, pool_idx = cache
        B = grad_scores.shape[0]
        # Linear gradients
        grad_lin_w = pool_out.T @ grad_scores + L2 * lin_w
        grad_lin_b = grad_scores.sum(axis=0)
        grad_pool = grad_scores @ lin_w.T  # (B, N_FILTERS)

        # Max pooling backward
        grad_conv = np.zeros_like(conv_out)
        for b in range(B):
            for f in range(N_FILTERS):
                idx = pool_idx[b, f]
                grad_conv[b, f, idx] = grad_pool[b, f]

        # Convolution backward
        grad_emb = np.zeros_like(X_emb)
        grad_conv_w = np.zeros_like(conv_w)
        L = d - KERNEL_SIZE + 1
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                # grad_conv_w[f, k] += X_emb[:, k:k+L].T @ grad_conv[:, f, :]
                grad_conv_w[f, k] = (X_emb[:, k:k+L].transpose(0,2,1) @ grad_conv[:, f, :, None]).squeeze(-1) + L2 * conv_w[f, k]
                # grad_emb[:, k:k+L] += grad_conv[:, f, :, None] @ conv_w[f, k, None, :]
                grad_emb[:, k:k+L] += grad_conv[:, f, :, None] @ conv_w[f, k, None, :]

        # Embedding gradient: accumulate over positions
        # We need to scatter-add grad_emb into grad_emb_table of shape (256, EMB_DIM)
        grad_emb_table = np.zeros_like(emb)
        # Xb is needed; we'll pass it via closure or recompute. Simpler: return grad_emb and Xb indices.
        # We'll handle embedding gradient in the training loop using the indices.
        return grad_emb_table, grad_emb, grad_conv_w, grad_lin_w, grad_lin_b

    # Training loop with validation for early stopping (but we fix epochs for determinism)
    best_val_acc = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        # Shuffle training data
        order = rng.permutation(train_size)
        X_tr_shuf, y_tr_shuf = X_tr[order], y_tr[order]
        for s in range(0, train_size, BATCH):
            Xb = X_tr_shuf[s:s+BATCH]
            yb = y_tr_shuf[s:s+BATCH]
            scores, cache = forward(Xb, training=True)
            grad_scores = loss_grad(scores, yb)
            # Backward
            grad_emb_table, grad_emb, grad_conv_w, grad_lin_w, grad_lin_b = backward(grad_scores, cache)
            # Embedding gradient: scatter add using Xb indices
            # grad_emb has shape (B, d, E). We need to add to grad_emb_table at indices Xb.
            # We'll do a simple loop (B*d is small)
            B = Xb.shape[0]
            for b in range(B):
                for i in range(d):
                    idx = Xb[b, i]
                    grad_emb_table[idx] += grad_emb[b, i]

            grads = [grad_emb_table, grad_conv_w, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy (optional, not used for early stopping to keep deterministic epochs)
        # We'll just compute for monitoring but not act on it.
        # Actually we must not use validation to change training length; we fix EPOCHS.
        # So we skip validation here.

    # After training, we have params. Write weights.bin
    emb, conv_w, lin_w, lin_b = params
    # Flatten in order: emb (256*E), conv_w (F*K*E), lin_w (F*C), lin_b (C)
    out = struct.pack("<6i", MAGIC, d, C, EMB_DIM, N_FILTERS, KERNEL_SIZE)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    unsigned char *wdata = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wdata;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], E = hdr[3], F = hdr[4], K = hdr[5];
    if (d != 64 || C != 2 || E != 1 || F != 16 || K != 5) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t offset = 24;
    const float *emb = (const float *)(wdata + offset); offset += 256 * E * sizeof(float);
    const float *conv_w = (const float *)(wdata + offset); offset += F * K * E * sizeof(float);
    const float *lin_w = (const float *)(wdata + offset); offset += F * C * sizeof(float);
    const float *lin_b = (const float *)(wdata + offset); offset += C * sizeof(float);
    if (offset != (size_t)nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int L = d - K + 1;  // 60

    // Buffers
    float *emb_seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc(F * L * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            emb_seq[j] = emb[xi[j]];  // E=1
        }

        // Valid convolution
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L; t++) {
                float sum = 0.0f;
                for (int kk = 0; kk < K; kk++) {
                    sum += emb_seq[t + kk] * conv_w[f * K + kk];
                }
                conv_out[f * L + t] = sum;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < L; t++) {
                float v = conv_out[f * L + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * lin_w[f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```