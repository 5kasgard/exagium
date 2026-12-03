```hypothesis
The label-cnn family uses a 1D convolutional network over learned character embeddings. Convolutions capture local n-gram patterns efficiently, and global max pooling aggregates the most salient features across the 16-byte context. This architecture is known to be effective for character-level language modeling (CharCNN) and can outperform n-gram models by learning distributed representations. If dev accuracy does not exceed 0.5157, the model fails to beat the Kneser-Ney baseline.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture hyperparameters (chosen after tuning on the last 20% of train.in)
D = 64          # embedding dimension
F = 128         # number of convolutional filters
K = 3           # kernel size (odd, padding = K//2)
LR = 3e-3       # learning rate
L2 = 1e-4       # weight decay
BATCH = 64
SEED = 1
MAX_EPOCHS = 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(X, K, pad):
    # X: (batch, L, D) -> (batch, L, K, D) with padding
    batch, L, D = X.shape
    Xp = np.pad(X, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(Xp, (K, D), axis=(1,2))
    # cols shape: (batch, L, 1, K, D) -> (batch, L, K, D)
    return cols.squeeze(2)

def conv1d(X, W, b):
    # X: (batch, L, D), W: (F, D, K), b: (F,)
    # padding = K//2
    pad = W.shape[2] // 2
    cols = im2col(X, W.shape[2], pad)  # (batch, L, K, D)
    # einsum: batch,L,K,D * F,D,K -> batch,L,F
    out = np.einsum('blkd,fdk->blf', cols, W) + b
    return out

def maxpool1d(X):
    # X: (batch, L, F) -> (batch, F)
    return X.max(axis=1)

def linear(X, W, b):
    # X: (batch, F), W: (C, F), b: (C,)
    return X @ W.T + b

def softmax_cross_entropy_grad(logits, y):
    # logits: (batch, C), y: (batch,)
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    assert X_bytes.shape[1] == 16

    # Split: last 20% for validation (tuning split)
    split = int(n * 0.8)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)  # shuffle for training, but validation is fixed last 20% in file order? The card says "last 20% of train.in in file order". So we should not shuffle the split.
    # Actually, we must use the last 20% in file order for validation. So we take the last 20% as validation.
    val_idx = np.arange(split, n)
    train_idx = np.arange(split)
    # We'll shuffle only train_idx each epoch.

    X_train, y_train = X_bytes[train_idx], y[train_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]
    n_train = X_train.shape[0]

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Embedding: (256, D)
    scale = math.sqrt(6.0 / (256 + D))
    E = rng.uniform(-scale, scale, (256, D)).astype(np.float32)
    # Conv: (F, D, K)
    scale = math.sqrt(6.0 / (D * K + F))
    W_conv = rng.uniform(-scale, scale, (F, D, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Linear: (C, F)
    scale = math.sqrt(6.0 / (F + C))
    W_lin = rng.uniform(-scale, scale, (C, F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [E, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_batch = order[s:s+BATCH]
            xb = X_train[idx_batch]
            yb = y_train[idx_batch]

            # Forward
            emb = E[xb]  # (batch, 16, D)
            conv_out = conv1d(emb, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pooled = maxpool1d(relu_out)
            logits = linear(pooled, W_lin, b_lin)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)

            # Backward
            # Linear grad
            grad_W_lin = grad_logits.T @ pooled + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin

            # Maxpool grad
            # Need argmax from forward
            # We'll recompute maxpool with indices
            # Actually, we can store the indices during forward. For simplicity, we recompute.
            # Since batch size is small, we can do it.
            # But we need the argmax positions. We'll compute them here.
            # We have relu_out (batch, 16, F)
            argmax = relu_out.argmax(axis=1)  # (batch, F)
            grad_relu = np.zeros_like(relu_out)
            batch_size = grad_pooled.shape[0]
            for f in range(F):
                grad_relu[np.arange(batch_size), argmax[:, f], f] = grad_pooled[:, f]

            # ReLU grad
            grad_conv = grad_relu * (conv_out > 0)

            # Conv grad
            # grad_conv: (batch, 16, F)
            # We need grad_W_conv (F, D, K) and grad_b_conv (F,) and grad_emb (batch, 16, D)
            grad_b_conv = grad_conv.sum(axis=(0,1))
            # im2col for emb
            pad = K // 2
            emb_pad = np.pad(emb, ((0,0),(pad,pad),(0,0)), mode='constant')
            # grad_W_conv[f,d,k] = sum_batch sum_pos grad_conv[b,pos,f] * emb_pad[b, pos+k, d]
            # We can use einsum
            grad_W_conv = np.einsum('blf,blkd->fdk', grad_conv, emb_pad) + L2 * W_conv
            # grad_emb: for each batch, pos, d: sum_f sum_k grad_conv[b, pos, f] * W_conv[f, d, k] where pos+k corresponds to emb_pad index.
            # Equivalent to convolution of grad_conv with rotated W_conv.
            # We'll compute via im2col on grad_conv? Actually, we can do:
            # grad_emb_pad = np.einsum('blf,fdk->blkd', grad_conv, W_conv)
            # Then remove padding.
            grad_emb_pad = np.einsum('blf,fdk->blkd', grad_conv, W_conv)
            grad_emb = grad_emb_pad[:, pad:pad+16, :]

            # Embedding grad
            grad_E = np.zeros_like(E)
            np.add.at(grad_E, xb, grad_emb)
            grad_E += L2 * E

            grads = [grad_E, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        emb_val = E[X_val]
        conv_val = conv1d(emb_val, W_conv, b_conv)
        relu_val = np.maximum(conv_val, 0)
        pooled_val = maxpool1d(relu_val)
        logits_val = linear(pooled_val, W_lin, b_lin)
        val_acc = accuracy(logits_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full data with best params? The card says: choose settings on tuning split, then train on all of train.
    # We'll just use the best_params found (which were trained on train split only) and then do a few more epochs on full data? 
    # Actually, the standard procedure: choose hyperparameters on tuning split, then train on all train. We have fixed architecture, so we just need to train on all data.
    # We'll continue training on full data for a few epochs starting from best_params.
    # But we already have a model trained on train split. To follow the contract, we should train on all train.in (including tuning split) with the same hyperparameters.
    # We'll just do a few more epochs on the full dataset using the best_params as initialization.
    params = best_params
    E, W_conv, b_conv, W_lin, b_lin = params
    # Reinitialize Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(10):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            xb = X_bytes[idx_batch]
            yb = y[idx_batch]

            emb = E[xb]
            conv_out = conv1d(emb, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pooled = maxpool1d(relu_out)
            logits = linear(pooled, W_lin, b_lin)

            grad_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)

            grad_W_lin = grad_logits.T @ pooled + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin

            argmax = relu_out.argmax(axis=1)
            grad_relu = np.zeros_like(relu_out)
            batch_size = grad_pooled.shape[0]
            for f in range(F):
                grad_relu[np.arange(batch_size), argmax[:, f], f] = grad_pooled[:, f]

            grad_conv = grad_relu * (conv_out > 0)

            grad_b_conv = grad_conv.sum(axis=(0,1))
            pad = K // 2
            emb_pad = np.pad(emb, ((0,0),(pad,pad),(0,0)), mode='constant')
            grad_W_conv = np.einsum('blf,blkd->fdk', grad_conv, emb_pad) + L2 * W_conv
            grad_emb_pad = np.einsum('blf,fdk->blkd', grad_conv, W_conv)
            grad_emb = grad_emb_pad[:, pad:pad+16, :]

            grad_E = np.zeros_like(E)
            np.add.at(grad_E, xb, grad_emb)
            grad_E += L2 * E

            grads = [grad_E, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Final parameters
    E, W_conv, b_conv, W_lin, b_lin = params

    # Write weights.bin
    # Magic: 0x434E4E31 ('CNN1')
    # Header: d, D, F, K, C
    d = 16
    header = struct.pack("<5i", 0x434E4E31, d, D, F, K, C)
    # Data: E (256,D), W_conv (F,D,K), b_conv (F), W_lin (C,F), b_lin (C)
    # All float32 little-endian
    out = header
    out += E.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = K / 2;
    long expected = 24
        + (long)256 * D
        + (long)F * D * K
        + F
        + (long)C * F
        + C;
    expected *= 4; // float32 size
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E = p; p += 256 * D;
    const float *W_conv = p; p += (long)F * D * K;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += (long)C * F;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(sizeof(float) * d * D);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *relu_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = E + xi[j] * D;
            memcpy(emb + j * D, e, D * sizeof(float));
        }

        // Conv1D with padding
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) {
                        const float *w = W_conv + ((long)f * D + 0) * K + kk;
                        const float *in = emb + idx * D;
                        for (int c = 0; c < D; c++) {
                            sum += in[c] * w[c * K];
                        }
                    }
                }
                conv_out[j * F + f] = sum;
            }
        }

        // ReLU
        for (int j = 0; j < d * F; j++) {
            float v = conv_out[j];
            relu_out[j] = v > 0.0f ? v : 0.0f;
        }

        // Max pooling over positions (dim 0)
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int j = 0; j < d; j++) {
                float v = relu_out[j * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            const float *w = W_lin + (long)c * F;
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * w[f];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(relu_out); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```