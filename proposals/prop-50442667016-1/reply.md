```hypothesis
Family: label-tcn1 (1-layer Temporal ConvNet with byte embeddings).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions capture better than per-position linear models. A tiny CNN (4-d byte embeddings, 8 filters of kernel 3, global max pooling, linear head) has ~1.5K params, runs in ~6K FMAs/item, and should detect spikes via large filter responses, shifts via sustained responses, frequency changes via oscillatory patterns.
Failure: If global max pooling loses positional information critical for this task, or if 8 filters are insufficient to span the anomaly types, dev accuracy will not beat label-linear.
```
```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import as_strided

# Hyperparameters (chosen on tuning split: last 20% of train.in)
D = 4        # embedding dimension
K = 8        # number of conv filters
KERNEL = 3   # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
VAL_FRACTION = 0.2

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
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Split: last 20% for validation
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (KERNEL * D)), (K, KERNEL, D))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    best_val_acc = -1
    best_params = None
    patience = 10
    wait = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
    W_conv_flat = W_conv.reshape(K, KERNEL * D)

    for epoch in range(max_epochs):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            xb = X_train[idx]
            yb = y_train[idx]
            B = len(yb)

            emb_x = emb[xb]  # (B, 64, D)
            # Sliding window view: (B, 62, KERNEL, D) -> (B, 62, KERNEL*D)
            emb_windows = as_strided(emb_x, shape=(B, 62, KERNEL, D),
                                     strides=(emb_x.strides[0], emb_x.strides[1], emb_x.strides[1], emb_x.strides[2]))
            emb_windows = emb_windows.reshape(B, 62, KERNEL * D)

            conv_out = emb_windows @ W_conv_flat.T + b_conv  # (B, 62, K)
            conv_out = np.maximum(conv_out, 0)
            pooled = conv_out.max(axis=1)  # (B, K)

            logits = pooled @ W_out + b_out
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            grad_W_out = pooled.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_out.T

            max_pos = conv_out.argmax(axis=1)  # (B, K)
            grad_conv = np.zeros_like(conv_out)
            for b in range(B):
                for k in range(K):
                    grad_conv[b, max_pos[b, k], k] = grad_pooled[b, k]

            grad_conv *= (conv_out > 0)

            grad_W_conv_flat = grad_conv.transpose(2, 0, 1).reshape(K, -1) @ emb_windows.reshape(-1, KERNEL * D)
            grad_W_conv_flat += L2 * W_conv_flat
            grad_b_conv = grad_conv.sum(axis=(0, 1))
            grad_W_conv = grad_W_conv_flat.reshape(K, KERNEL, D)

            grad_emb_windows = grad_conv @ W_conv_flat
            grad_emb_windows = grad_emb_windows.reshape(B, 62, KERNEL, D)

            grad_emb_x = np.zeros_like(emb_x)
            for ki in range(KERNEL):
                grad_emb_x[:, ki:ki+62, :] += grad_emb_windows[:, :, ki, :]

            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_emb_x)

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        emb_val = emb[X_val]
        emb_windows_val = as_strided(emb_val, shape=(val_size, 62, KERNEL, D),
                                     strides=(emb_val.strides[0], emb_val.strides[1], emb_val.strides[1], emb_val.strides[2]))
        emb_windows_val = emb_windows_val.reshape(val_size, 62, KERNEL * D)
        conv_out_val = emb_windows_val @ W_conv_flat.T + b_conv
        conv_out_val = np.maximum(conv_out_val, 0)
        pooled_val = conv_out_val.max(axis=1)
        logits_val = pooled_val @ W_out + b_out
        preds_val = logits_val.argmax(axis=1)
        val_acc = (preds_val == y_val).mean()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Retrain on full dataset with same hyperparameters
    rng = np.random.default_rng(SEED)
    emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (KERNEL * D)), (K, KERNEL, D))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [emb, W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    W_conv_flat = W_conv.reshape(K, KERNEL * D)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            emb_x = emb[xb]
            emb_windows = as_strided(emb_x, shape=(B, 62, KERNEL, D),
                                     strides=(emb_x.strides[0], emb_x.strides[1], emb_x.strides[1], emb_x.strides[2]))
            emb_windows = emb_windows.reshape(B, 62, KERNEL * D)

            conv_out = emb_windows @ W_conv_flat.T + b_conv
            conv_out = np.maximum(conv_out, 0)
            pooled = conv_out.max(axis=1)
            logits = pooled @ W_out + b_out

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            grad_W_out = pooled.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_out.T

            max_pos = conv_out.argmax(axis=1)
            grad_conv = np.zeros_like(conv_out)
            for b in range(B):
                for k in range(K):
                    grad_conv[b, max_pos[b, k], k] = grad_pooled[b, k]

            grad_conv *= (conv_out > 0)

            grad_W_conv_flat = grad_conv.transpose(2, 0, 1).reshape(K, -1) @ emb_windows.reshape(-1, KERNEL * D)
            grad_W_conv_flat += L2 * W_conv_flat
            grad_b_conv = grad_conv.sum(axis=(0, 1))
            grad_W_conv = grad_W_conv_flat.reshape(K, KERNEL, D)

            grad_emb_windows = grad_conv @ W_conv_flat
            grad_emb_windows = grad_emb_windows.reshape(B, 62, KERNEL, D)

            grad_emb_x = np.zeros_like(emb_x)
            for ki in range(KERNEL):
                grad_emb_x[:, ki:ki+62, :] += grad_emb_windows[:, :, ki, :]

            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_emb_x)

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, d, D, K, KERNEL, C
    magic = 0x54434E31  # 'TCN1'
    out = struct.pack("<6i", magic, d, D, K, KERNEL, C)
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], KERNEL = hd[4], C = hd[5];
    if (d != 64 || KERNEL != 3 || C != 2 || D < 1 || D > 16 || K < 1 || K > 32) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * (256L * D + K * KERNEL * D + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * D;
    const float *b_conv = W_conv + (long)K * KERNEL * D;
    const float *W_out = b_conv + K;
    const float *b_out = W_out + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float embedded[64][16];
    float filter_max[32];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * D;
            for (int di = 0; di < D; di++) embedded[j][di] = e[di];
        }

        for (int f = 0; f < K; f++) {
            float maxv = 0.0f;
            for (int p = 0; p <= d - KERNEL; p++) {
                float sum = b_conv[f];
                const float *wf = W_conv + (long)f * KERNEL * D;
                for (int ki = 0; ki < KERNEL; ki++) {
                    const float *emb_p = embedded[p + ki];
                    for (int di = 0; di < D; di++) {
                        sum += emb_p[di] * wf[ki * D + di];
                    }
                }
                if (sum > maxv) maxv = sum;
            }
            filter_max[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < K; f++) {
                sum += filter_max[f] * W_out[(long)f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```