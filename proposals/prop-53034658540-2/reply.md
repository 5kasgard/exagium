```hypothesis
Family: label-cnn1d (1D CNN with byte embedding). The anomaly task involves local temporal patterns (spikes, level shifts, frequency changes) in 64-sample quantized sinusoids. A small 1D convolution over learned byte embeddings can detect these local motifs better than a linear model, while staying extremely lightweight (≈3k parameters). If dev accuracy does not exceed label-linear by at least 0.5% or if inference cost per item exceeds 2× label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size
C = 2          # classes (from card)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRACTION = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation (tuning split)
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_train, y_train = X_bytes[:train_size], y[:train_size]
    X_val, y_val = X_bytes[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb, training=True):
        # Xb: (batch, d) uint8
        # Embedding lookup
        x_emb = emb[Xb]  # (batch, d, E)
        # Conv1D valid
        out_len = d - K + 1
        conv_out = np.zeros((Xb.shape[0], out_len, F), np.float32)
        for f in range(F):
            for t in range(out_len):
                window = x_emb[:, t:t+K, :]  # (batch, K, E)
                # dot product over K and E
                conv_out[:, t, f] = np.sum(window * conv_w[f].T, axis=(1,2)) + conv_b[f]
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global max pooling over time
        pooled = np.max(conv_out, axis=1)  # (batch, F)
        # Linear
        logits = pooled @ lin_w + lin_b  # (batch, C)
        return logits, pooled, conv_out, x_emb

    def loss_grad(logits, yb):
        # Cross-entropy gradient w.r.t logits
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)

    def accuracy(logits, yb):
        pred = np.argmax(logits, axis=1)
        return np.mean(pred == yb)

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, pooled, conv_out, x_emb = forward(Xb)
            g_logits = loss_grad(logits, yb)

            # Backprop
            # Linear grad
            g_lin_w = pooled.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ lin_w.T

            # Max pooling grad: pass gradient only to max positions
            g_conv_out = np.zeros_like(conv_out)
            for b in range(Xb.shape[0]):
                for f in range(F):
                    max_pos = np.argmax(conv_out[b, :, f])
                    g_conv_out[b, max_pos, f] = g_pooled[b, f]

            # ReLU grad
            g_conv_out[conv_out <= 0] = 0

            # Conv grad
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for t_ in range(d - K + 1):
                    window = x_emb[:, t_:t_+K, :]  # (batch, K, E)
                    g_window = g_conv_out[:, t_, f:f+1]  # (batch, 1)
                    # g_conv_w[f] += sum over batch of window * g_window
                    # window: (batch, K, E), g_window: (batch, 1) -> (K, E)
                    g_conv_w[f] += np.sum(window * g_window[:, None, None], axis=0).T
                g_conv_b[f] = g_conv_out[:, :, f].sum()
            g_conv_w += L2 * conv_w

            # Embedding grad
            g_emb = np.zeros_like(emb)
            for b in range(Xb.shape[0]):
                for t_ in range(d - K + 1):
                    for k in range(K):
                        pos = t_ + k
                        byte_val = Xb[b, pos]
                        g_emb[byte_val] += np.sum(conv_w[:, :, k].T * g_conv_out[b, t_, :], axis=0)

            grads = [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        val_logits, _, _, _ = forward(X_val)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on all data for best_epoch epochs
    print(f"Best epoch: {best_epoch}, val acc: {best_val_acc:.4f}", file=sys.stderr)
    params = best_params
    emb, conv_w, conv_b, lin_w, lin_b = params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, pooled, conv_out, x_emb = forward(Xb)
            g_logits = loss_grad(logits, yb)

            g_lin_w = pooled.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ lin_w.T

            g_conv_out = np.zeros_like(conv_out)
            for b in range(Xb.shape[0]):
                for f in range(F):
                    max_pos = np.argmax(conv_out[b, :, f])
                    g_conv_out[b, max_pos, f] = g_pooled[b, f]

            g_conv_out[conv_out <= 0] = 0

            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for t_ in range(d - K + 1):
                    window = x_emb[:, t_:t_+K, :]
                    g_window = g_conv_out[:, t_, f:f+1]
                    g_conv_w[f] += np.sum(window * g_window[:, None, None], axis=0).T
                g_conv_b[f] = g_conv_out[:, :, f].sum()
            g_conv_w += L2 * conv_w

            g_emb = np.zeros_like(emb)
            for b in range(Xb.shape[0]):
                for t_ in range(d - K + 1):
                    for k in range(K):
                        pos = t_ + k
                        byte_val = Xb[b, pos]
                        g_emb[byte_val] += np.sum(conv_w[:, :, k].T * g_conv_out[b, t_, :], axis=0)

            grads = [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, F, K, C, then arrays in order
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    emb_bytes = emb.astype("<f4").tobytes()
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    lin_w_bytes = lin_w.astype("<f4").tobytes()
    lin_b_bytes = lin_b.astype("<f4").tobytes()
    out = header + emb_bytes + conv_w_bytes + conv_b_bytes + lin_w_bytes + lin_b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* 1D CNN with byte embedding for anomaly detection: ./infer weights.bin in.rec N */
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
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E != 8 || F != 16 || K != 3) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24
        + 4L * 256 * E
        + 4L * F * E * K
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_emb[64][8];
    float conv_out[62][16];
    float pooled[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) x_emb[t][j] = e[j];
        }

        // Conv1D valid + ReLU
        int out_len = d - K + 1; // 62
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * E * K;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *wfk = wf + kk * E;
                    const float *xe = x_emb[t + kk];
                    for (int j = 0; j < E; j++) sum += xe[j] * wfk[j];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < out_len; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```