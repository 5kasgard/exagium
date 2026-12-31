```hypothesis
Family: label-conv1d – a 1D convolutional network with per-position byte embeddings.
Why: The anomaly signal is local in time (spikes, level shifts, frequency changes). A small convolutional layer (kernel 5, 16 filters) over learned per-position embeddings captures these patterns better than a linear model, while global average pooling and a final linear layer keep inference fast (≈80k FLOPs/item).
Failure: If dev accuracy does not exceed label-linear by >0.5% or inference cost exceeds 2× label-linear.
```

```python
"""label-conv1d: 1D convolution over per-position byte embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embed[64][256][E] -> Conv1D(K=5, F filters, ReLU) -> GlobalAvgPool -> Linear(C=2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all 4000 rows."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
E = 16          # embedding size per position
F = 16          # number of convolutional filters
K = 5           # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    n = X.shape[0]          # 4000

    # Split: first 80% train, last 20% tune (by file order)
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)   # (64, 256, E)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [embed, W_conv, b_conv, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch, training=True):
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        # embed shape (d, 256, E), X_batch (B, d)
        # We want for each position j: embed[j, X_batch[:, j], :]
        emb = np.empty((B, d, E), dtype=np.float32)
        for j in range(d):
            emb[:, j, :] = embed[j, X_batch[:, j], :]
        # Conv1D with same padding (pad = K//2)
        pad = K // 2
        conv_out = np.zeros((B, d, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                pos = k - pad
                if pos < 0:
                    # left padding: zero
                    src = emb[:, :d+pos, :]  # (B, d+pos, E)
                    w = W_conv[f, k, :]      # (E,)
                    conv_out[:, -pos:, f] += src @ w
                elif pos > 0:
                    src = emb[:, pos:, :]
                    w = W_conv[f, k, :]
                    conv_out[:, :-pos, f] += src @ w
                else:
                    w = W_conv[f, k, :]
                    conv_out[:, :, f] += emb @ w
            conv_out[:, :, f] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling
        pooled = conv_out.mean(axis=1)  # (B, F)
        # Output linear
        logits = pooled @ W_out + b_out  # (B, C)
        return emb, conv_out, pooled, logits

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        emb, conv_out, pooled, logits = forward(X_batch)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Output layer gradients
        dW_out = pooled.T @ dlogits + L2 * W_out
        db_out = dlogits.sum(axis=0)
        # Pooled gradients
        dpooled = dlogits @ W_out.T
        # Conv_out gradients (after pooling)
        dconv_out = dpooled[:, np.newaxis, :] / d  # (B, 1, F) -> (B, d, F) by broadcasting
        # ReLU backprop
        dconv_out[conv_out == 0] = 0
        # Conv weight and bias gradients
        dW_conv = np.zeros_like(W_conv)
        db_conv = np.zeros_like(b_conv)
        dembed = np.zeros_like(emb)
        pad = K // 2
        for f in range(F):
            for k in range(K):
                pos = k - pad
                w = W_conv[f, k, :]
                if pos < 0:
                    # dW_conv[f,k] += emb[:, :d+pos, :].T @ dconv_out[:, -pos:, f]
                    dW_conv[f, k, :] += emb[:, :d+pos, :].transpose(1,0,2).reshape(d+pos, -1).T @ dconv_out[:, -pos:, f].reshape(-1)
                    # dembed[:, :d+pos, :] += dconv_out[:, -pos:, f][:, :, np.newaxis] * w
                    dembed[:, :d+pos, :] += dconv_out[:, -pos:, f][:, :, np.newaxis] * w
                elif pos > 0:
                    dW_conv[f, k, :] += emb[:, pos:, :].transpose(1,0,2).reshape(d-pos, -1).T @ dconv_out[:, :-pos, f].reshape(-1)
                    dembed[:, pos:, :] += dconv_out[:, :-pos, f][:, :, np.newaxis] * w
                else:
                    dW_conv[f, k, :] += emb.transpose(1,0,2).reshape(d, -1).T @ dconv_out[:, :, f].reshape(-1)
                    dembed += dconv_out[:, :, f][:, :, np.newaxis] * w
            db_conv[f] = dconv_out[:, :, f].sum()
        # Embedding gradients: accumulate per position
        dembed_params = np.zeros_like(embed)
        for j in range(d):
            # dembed[:, j, :] shape (B, E)
            # X_batch[:, j] shape (B,) indices 0..255
            np.add.at(dembed_params[j], X_batch[:, j], dembed[:, j, :])
        dembed_params += L2 * embed
        grads = [dembed_params, dW_conv, db_conv, dW_out, db_out]
        return loss, grads

    def evaluate(X_eval, y_eval):
        _, _, _, logits = forward(X_eval, training=False)
        preds = logits.argmax(axis=1)
        return (preds == y_eval).mean()

    best_acc = -1.0
    best_epoch = 0
    best_params = None

    print("Training on 3200, tuning on 800...", file=sys.stderr)
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx_batch = order[s:s+BATCH]
            X_batch, y_batch = X_train[idx_batch], y_train[idx_batch]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        acc = evaluate(X_tune, y_tune)
        print(f"Epoch {epoch}: tune accuracy {acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    print(f"Best epoch {best_epoch} with accuracy {best_acc:.4f}", file=sys.stderr)
    # Retrain on all data for best_epoch epochs
    params = [p.copy() for p in best_params]  # start from best? Actually retrain from scratch with same seed.
    # We'll reinitialize and train on full data for best_epoch epochs.
    rng = np.random.default_rng(SEED)
    embed = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)
    params = [embed, W_conv, b_conv, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    print(f"Retraining on all 4000 rows for {best_epoch} epochs...", file=sys.stderr)
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            X_batch, y_batch = X[idx_batch], y[idx_batch]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434F4E56 ('CONV' in ASCII, little-endian int)
    # Header: magic, d, E, F, K, C (6 int32)
    header = struct.pack("<6i", 0x434F4E56, d, E, F, K, C)
    # Data order: embed (d*256*E), W_conv (F*K*E), b_conv (F), W_out (F*C), b_out (C)
    embed_flat = params[0].astype("<f4").tobytes()
    W_conv_flat = params[1].astype("<f4").tobytes()
    b_conv_flat = params[2].astype("<f4").tobytes()
    W_out_flat = params[3].astype("<f4").tobytes()
    b_out_flat = params[4].astype("<f4").tobytes()
    out = header + embed_flat + W_conv_flat + b_conv_flat + W_out_flat + b_out_flat
    open(sys.argv[4], "wb").write(out)
    print(f"Written weights.bin ({len(out)} bytes)", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x434F4E56), d, E, F, K, C; then float32 arrays:
 *   embed[d][256][E], W_conv[F][K][E], b_conv[F], W_out[F][C], b_out[C] */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 16 || F != 16 || K != 5 || C != 2) {
        fprintf(stderr, "unexpected dimensions: d=%d E=%d F=%d K=%d C=%d\n", d, E, F, K, C); return 3;
    }
    long expected = 24
        + 4L * d * 256 * E
        + 4L * F * K * E
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *W_conv = embed + d * 256 * E;
    const float *b_conv = W_conv + F * K * E;
    const float *W_out = b_conv + F;
    const float *b_out = W_out + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float emb[64][16];          // embedded sequence
    float conv_out[64][16];     // convolution output per position per filter
    float pooled[16];           // global average pooled
    float logits[2];            // output logits

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + (j * 256 + xi[j]) * E;
            for (int e_idx = 0; e_idx < E; e_idx++) emb[j][e_idx] = e[e_idx];
        }

        // Conv1D with same padding (pad = K//2 = 2)
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) conv_out[p][f] = b_conv[f];
            for (int kk = 0; kk < K; kk++) {
                int pos_in = kk - pad;
                const float *w = W_conv + (f * K + kk) * E;
                if (pos_in < 0) {
                    for (int p = -pos_in; p < d; p++) {
                        for (int e = 0; e < E; e++) conv_out[p][f] += emb[p + pos_in][e] * w[e];
                    }
                } else if (pos_in > 0) {
                    for (int p = 0; p < d - pos_in; p++) {
                        for (int e = 0; e < E; e++) conv_out[p][f] += emb[p + pos_in][e] * w[e];
                    }
                } else {
                    for (int p = 0; p < d; p++) {
                        for (int e = 0; e < E; e++) conv_out[p][f] += emb[p][e] * w[e];
                    }
                }
            }
            // ReLU
            for (int p = 0; p < d; p++) if (conv_out[p][f] < 0.0f) conv_out[p][f] = 0.0f;
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p][f];
            pooled[f] = sum / d;
        }

        // Output linear
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_out[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```