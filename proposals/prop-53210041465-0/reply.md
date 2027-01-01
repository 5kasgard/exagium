```hypothesis
The anomalies (spike, level shift, frequency change) are local temporal patterns in the 64-sample windows. A linear model on per-sample embeddings (label-linear) cannot capture these multi-sample interactions efficiently. A tiny 1D CNN with an embedding layer (8 dims), 16 filters of width 3, ReLU, global max-pooling, and a 2-class linear head adds only ~2.5k parameters and ~25k multiply-adds per item but should detect local anomalies far better. If dev accuracy does not exceed label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed architecture hyper-parameters (chosen on tuning split, then frozen)
EMB_DIM = 8
N_FILTERS = 16
FILTER_W = 3
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
VAL_FRACTION = 0.2  # last 20% of train.in for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def xavier_uniform(shape, fan_in):
    limit = math.sqrt(6.0 / fan_in)
    return np.random.uniform(-limit, limit, shape).astype(np.float32)

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # gradient w.r.t logits

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 64
    n = X.shape[0]          # 4000

    # Split: last 20% for validation (tuning)
    val_n = int(n * VAL_FRACTION)
    train_n = n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val,   y_val   = X[train_n:], y[train_n:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = xavier_uniform((256, EMB_DIM), 256)
    conv_w = xavier_uniform((N_FILTERS, EMB_DIM, FILTER_W), EMB_DIM * FILTER_W)
    conv_b = np.zeros(N_FILTERS, np.float32)
    lin_w = xavier_uniform((N_FILTERS, C), N_FILTERS)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        emb_seq = emb[X_batch]  # fancy indexing
        # Pad for conv (zero padding on both sides to keep length d)
        pad = FILTER_W // 2
        emb_pad = np.pad(emb_seq, ((0,0), (pad, pad), (0,0)), mode='constant')
        # Convolution: (B, d, N_FILTERS)
        conv_out = np.zeros((B, d, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            # vectorized over batch and positions
            for i in range(d):
                window = emb_pad[:, i:i+FILTER_W, :]  # (B, 3, E)
                conv_out[:, i, f] = np.sum(window * conv_w[f], axis=(1,2)) + conv_b[f]
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global max pooling over time: (B, N_FILTERS)
        pooled = conv_out.max(axis=1)
        # Linear
        logits = pooled @ lin_w + lin_b
        return logits, pooled, conv_out, emb_seq, emb_pad

    def backward(X_batch, y_batch, logits, pooled, conv_out, emb_seq, emb_pad):
        B = X_batch.shape[0]
        # Gradient w.r.t logits
        g_logits = softmax_cross_entropy_grad(logits, y_batch)  # (B, C)
        # Linear gradients
        g_lin_w = pooled.T @ g_logits + L2 * lin_w
        g_lin_b = g_logits.sum(axis=0)
        g_pooled = g_logits @ lin_w.T  # (B, N_FILTERS)
        # Max-pool gradient: route to max positions
        g_conv = np.zeros_like(conv_out)
        max_pos = conv_out.argmax(axis=1)  # (B, N_FILTERS)
        for b in range(B):
            for f in range(N_FILTERS):
                g_conv[b, max_pos[b, f], f] = g_pooled[b, f]
        # ReLU gradient
        g_conv *= (conv_out > 0)
        # Convolution gradients
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = np.zeros_like(conv_b)
        g_emb_pad = np.zeros_like(emb_pad)
        for f in range(N_FILTERS):
            g_conv_b[f] = g_conv[:, :, f].sum()
            for i in range(d):
                window = emb_pad[:, i:i+FILTER_W, :]  # (B, 3, E)
                g = g_conv[:, i, f:i+1]  # (B, 1)
                g_conv_w[f] += np.sum(window * g[:, :, np.newaxis], axis=0)  # (3, E)
                g_emb_pad[:, i:i+FILTER_W, :] += g[:, :, np.newaxis] * conv_w[f]
        g_conv_w += L2 * conv_w
        # Embedding gradients: scatter-add from g_emb_pad (remove padding)
        g_emb = np.zeros_like(emb)
        pad = FILTER_W // 2
        g_emb_seq = g_emb_pad[:, pad:pad+d, :]  # (B, d, E)
        # Use np.add.at for scatter-add
        for b in range(B):
            for i in range(d):
                idx = X_batch[b, i]
                np.add.at(g_emb, idx, g_emb_seq[b, i])
        return [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]

    def evaluate(X_eval, y_eval):
        correct = 0
        for s in range(0, len(X_eval), BATCH):
            xb = X_eval[s:s+BATCH]
            yb = y_eval[s:s+BATCH]
            logits, _, _, _, _ = forward(xb)
            pred = logits.argmax(axis=1)
            correct += (pred == yb).sum()
        return correct / len(X_eval)

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, pooled, conv_out, emb_seq, emb_pad = forward(xb)
            grads = backward(xb, yb, logits, pooled, conv_out, emb_seq, emb_pad)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stopping if no improvement for 20 epochs
        if epoch - best_epoch > 20:
            break

    # Retrain on full data for best_epoch+1 epochs
    if best_params is not None:
        params = best_params
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(best_epoch + 1):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s+BATCH]
                xb, yb = X[idx], y[idx]
                logits, pooled, conv_out, emb_seq, emb_pad = forward(xb)
                grads = backward(xb, yb, logits, pooled, conv_out, emb_seq, emb_pad)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    emb, conv_w, conv_b, lin_w, lin_b = params

    # Serialize weights
    # Magic: 0x434E4E31 ('CNN1')
    # int32: magic, d, EMB_DIM, N_FILTERS, FILTER_W, C
    # float32: emb[256*EMB_DIM], conv_w[N_FILTERS*EMB_DIM*FILTER_W], conv_b[N_FILTERS],
    #          lin_w[N_FILTERS*C], lin_b[C]
    header = struct.pack("<6i", 0x434E4E31, d, EMB_DIM, N_FILTERS, FILTER_W, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], FW = hd[4], C = hd[5];
    if (d != 64 || E != 8 || K != 16 || FW != 3 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24 + 4L * (256L * E + K * E * FW + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + K * E * FW;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(emb_seq + j * E, e, E * sizeof(float));
        }

        // Convolution with zero padding (FW=3, pad=1)
        for (int f = 0; f < K; f++) {
            const float *wf = conv_w + f * E * FW;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int fw = 0; fw < FW; fw++) {
                    int idx = j + fw - 1; // pad=1
                    if (idx >= 0 && idx < d) {
                        const float *e = emb_seq + idx * E;
                        for (int c = 0; c < E; c++) sum += e[c] * wf[fw * E + c];
                    }
                }
                conv_out[j * K + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < K; f++) {
            float mx = conv_out[f];
            for (int j = 1; j < d; j++) {
                float v = conv_out[j * K + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * lin_w[f * C + c];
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