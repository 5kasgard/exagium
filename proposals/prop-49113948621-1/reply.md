```hypothesis
We propose a "Multi-scale Dilated CNN" family (label-dilated-cnn) that uses dilated convolutions over learned character embeddings to capture n-grams of varying lengths efficiently. Dilated convolutions expand the receptive field without extra parameters, modeling long-range dependencies in the 16-byte context. Global average pooling and a final dense layer provide translation-invariant classification. This should beat Kneser-Ney (0.5157) by learning distributed representations that generalize across similar characters and contexts. If dev accuracy remains below 0.5157, it indicates the 24k training items are insufficient for the model to surpass a well-tuned n-gram baseline.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (will be tuned on the last 20% of train.in)
SEED = 1
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS_TUNE = 10
EPOCHS_FULL = 30
EMBED_DIM = 32
NUM_FILTERS = 64
KERNEL_SIZES = [2, 3, 4, 5]  # fixed for this family

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window_shape, axis=1):
    """numpy.lib.stride_tricks.sliding_window_view compatible"""
    return np.lib.stride_tricks.sliding_window_view(x, window_shape, axis=axis)

class DilatedCNN:
    def __init__(self, embed_dim, num_filters, kernel_sizes, seq_len, num_classes, rng):
        self.embed_dim = embed_dim
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.rng = rng
        # Embedding: 256 x embed_dim
        self.emb = (rng.uniform(-1, 1, (256, embed_dim)) * math.sqrt(6.0 / 256)).astype(np.float32)
        # Conv weights and biases for each kernel size
        self.conv_W = []
        self.conv_b = []
        for K in kernel_sizes:
            fan_in = embed_dim * K
            W = (rng.uniform(-1, 1, (num_filters, embed_dim, K)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
            b = np.zeros(num_filters, np.float32)
            self.conv_W.append(W)
            self.conv_b.append(b)
        # Dense layer
        total_filters = num_filters * len(kernel_sizes)
        fan_in = total_filters
        self.dense_W = (rng.uniform(-1, 1, (total_filters, num_classes)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        self.dense_b = np.zeros(num_classes, np.float32)
        # Adam state
        self.params = [self.emb] + self.conv_W + self.conv_b + [self.dense_W, self.dense_b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X_idx):
        """X_idx: (N, seq_len) uint8 -> returns logits (N, C), and caches for backward"""
        N = X_idx.shape[0]
        # Embedding lookup
        X_emb = self.emb[X_idx]  # (N, seq_len, embed_dim)
        caches = {'X_emb': X_emb, 'X_idx': X_idx}
        pool_outs = []
        for ki, K in enumerate(self.kernel_sizes):
            W = self.conv_W[ki]
            b = self.conv_b[ki]
            # patches: (N, seq_len-K+1, embed_dim, K)
            patches = sliding_window_view(X_emb, (K,), axis=1)
            # conv: (N, seq_len-K+1, num_filters)
            conv_out = np.einsum('npdk,fdk->npf', patches, W) + b
            relu_out = np.maximum(conv_out, 0)
            # global average pooling
            pool_out = relu_out.mean(axis=1)  # (N, num_filters)
            pool_outs.append(pool_out)
            caches[f'patches_{ki}'] = patches
            caches[f'conv_out_{ki}'] = conv_out
            caches[f'relu_out_{ki}'] = relu_out
        concat = np.concatenate(pool_outs, axis=1)  # (N, total_filters)
        caches['concat'] = concat
        logits = concat @ self.dense_W + self.dense_b  # (N, C)
        return logits, caches

    def loss_grad(self, logits, y):
        """Cross-entropy loss and gradient wrt logits"""
        N = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(N), y] -= 1.0
        grad /= N
        return loss, grad.astype(np.float32)

    def backward(self, caches, grad_logits):
        """Compute gradients for all parameters"""
        N = caches['X_idx'].shape[0]
        grads = [np.zeros_like(p) for p in self.params]
        param_idx = 0

        # Dense layer gradients
        concat = caches['concat']
        grads[param_idx + 8] = concat.T @ grad_logits  # dense_W
        grads[param_idx + 9] = grad_logits.sum(axis=0)  # dense_b
        grad_concat = grad_logits @ self.dense_W.T  # (N, total_filters)

        # Backprop through each kernel
        grad_X_emb = np.zeros_like(caches['X_emb'])
        for ki, K in enumerate(self.kernel_sizes):
            pool_grad = grad_concat[:, ki*self.num_filters:(ki+1)*self.num_filters]  # (N, num_filters)
            relu_out = caches[f'relu_out_{ki}']
            conv_out = caches[f'conv_out_{ki}']
            patches = caches[f'patches_{ki}']
            L_out = relu_out.shape[1]

            # Average pooling backward: distribute equally
            grad_relu = pool_grad[:, None, :] / L_out  # (N, L_out, num_filters)
            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Conv weight and bias gradients
            W = self.conv_W[ki]
            b = self.conv_b[ki]
            grads[param_idx + 1 + 2*ki] = np.einsum('npf,npdk->fdk', grad_conv, patches)  # conv_W
            grads[param_idx + 2 + 2*ki] = grad_conv.sum(axis=(0,1))  # conv_b

            # Gradient wrt patches
            grad_patches = np.einsum('npf,fdk->npdk', grad_conv, W)

            # Accumulate gradient to X_emb (inverse of sliding window view)
            # We can use np.add.at on the original X_emb indices
            # But simpler: since we have patches view, we can add back by iterating over kernel positions
            # For each offset k in 0..K-1, patches[:, :, :, k] corresponds to X_emb[:, offset:offset+L_out, :]
            for k in range(K):
                grad_X_emb[:, k:k+L_out, :] += grad_patches[:, :, :, k]

        # Embedding gradient
        X_idx = caches['X_idx']
        # grad_X_emb is (N, seq_len, embed_dim)
        # We need to accumulate per embedding index
        for i in range(256):
            mask = (X_idx == i)
            if mask.any():
                grads[0][i] = grad_X_emb[mask].sum(axis=0)

        return grads

    def adam_step(self, grads, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # L2 regularization
            if p is not self.dense_b and p is not self.conv_b[0] and p is not self.conv_b[1] and p is not self.conv_b[2] and p is not self.conv_b[3]:
                p -= lr * L2 * p

    def save(self, path):
        """Save weights in custom binary format"""
        magic = 0x434E4E31  # 'CNN1'
        version = 1
        header = struct.pack('<iiiiiiii',
                             magic, version,
                             self.embed_dim, self.num_filters,
                             len(self.kernel_sizes), self.seq_len, self.num_classes, 0)
        # kernel sizes (4 ints)
        ks = np.array(self.kernel_sizes + [0]*(4-len(self.kernel_sizes)), dtype=np.int32)
        header += ks.tobytes()
        with open(path, 'wb') as f:
            f.write(header)
            f.write(self.emb.astype('<f4').tobytes())
            for W, b in zip(self.conv_W, self.conv_b):
                f.write(W.astype('<f4').tobytes())
                f.write(b.astype('<f4').tobytes())
            f.write(self.dense_W.astype('<f4').tobytes())
            f.write(self.dense_b.astype('<f4').tobytes())

def evaluate(model, X_idx, y):
    logits, _ = model.forward(X_idx)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_recs = records(train_in)
    y_recs = records(train_key)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Small grid search on validation set
    best_val = -1
    best_model = None
    best_config = None
    for lr in [1e-3, 3e-3]:
        for nf in [32, 64]:
            model = DilatedCNN(EMBED_DIM, nf, KERNEL_SIZES, 16, card["classes"], rng)
            # Train for a few epochs
            for epoch in range(EPOCHS_TUNE):
                order = rng.permutation(len(X_train))
                for s in range(0, len(X_train), BATCH):
                    idx = order[s:s+BATCH]
                    logits, caches = model.forward(X_train[idx])
                    loss, grad_logits = model.loss_grad(logits, y_train[idx])
                    grads = model.backward(caches, grad_logits)
                    model.adam_step(grads, lr=lr)
            val_acc = evaluate(model, X_val, y_val)
            if val_acc > best_val:
                best_val = val_acc
                best_model = model
                best_config = (lr, nf)

    # Retrain best model on full data
    model = DilatedCNN(EMBED_DIM, best_config[1], KERNEL_SIZES, 16, card["classes"], rng)
    for epoch in range(EPOCHS_FULL):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            logits, caches = model.forward(X[idx])
            loss, grad_logits = model.loss_grad(logits, y[idx])
            grads = model.backward(caches, grad_logits)
            model.adam_step(grads, lr=best_config[0])

    model.save(weights_out)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 36 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hd[1];
    int embed_dim = hd[2];
    int num_filters = hd[3];
    int num_kernels = hd[4];
    int seq_len = hd[5];
    int num_classes = hd[6];
    int32_t *ks_ptr = hd + 8;  // 4 ints
    int kernel_sizes[4];
    for (int i = 0; i < 4; i++) kernel_sizes[i] = ks_ptr[i];
    // pointer to float data after header (36 bytes + 4*4 = 52 bytes, align to 4)
    float *fp = (float *)(wb + 52);

    // Embedding: 256 * embed_dim
    float *emb = fp; fp += 256 * embed_dim;
    // Conv weights and biases
    float *conv_W[4];
    float *conv_b[4];
    for (int ki = 0; ki < num_kernels; ki++) {
        int K = kernel_sizes[ki];
        conv_W[ki] = fp; fp += num_filters * embed_dim * K;
        conv_b[ki] = fp; fp += num_filters;
    }
    int total_filters = num_filters * num_kernels;
    float *dense_W = fp; fp += total_filters * num_classes;
    float *dense_b = fp; fp += num_classes;

    // Validate size
    long expected = 52 + 4L * (256L * embed_dim);
    for (int ki = 0; ki < num_kernels; ki++) {
        int K = kernel_sizes[ki];
        expected += 4L * (num_filters * embed_dim * K + num_filters);
    }
    expected += 4L * (total_filters * num_classes + num_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *emb_seq = malloc(seq_len * embed_dim * sizeof(float));
    float *conv_out = malloc((seq_len) * num_filters * sizeof(float)); // max seq_len
    float *pool_out = malloc(total_filters * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != seq_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, seq_len); return 3; }

        // Embedding lookup
        for (int p = 0; p < seq_len; p++) {
            float *dst = emb_seq + p * embed_dim;
            const float *src = emb + xi[p] * embed_dim;
            memcpy(dst, src, embed_dim * sizeof(float));
        }

        // Convolutions + global average pooling
        int pool_idx = 0;
        for (int ki = 0; ki < num_kernels; ki++) {
            int K = kernel_sizes[ki];
            int L_out = seq_len - K + 1;
            float *W = conv_W[ki];
            float *b = conv_b[ki];
            // Initialize conv_out to bias
            for (int f = 0; f < num_filters; f++) {
                for (int t = 0; t < L_out; t++) {
                    conv_out[t * num_filters + f] = b[f];
                }
            }
            // Convolution: for each position t, each filter f, sum over d,k
            for (int t = 0; t < L_out; t++) {
                for (int kk = 0; kk < K; kk++) {
                    const float *emb_vec = emb_seq + (t + kk) * embed_dim;
                    for (int f = 0; f < num_filters; f++) {
                        float sum = 0.0f;
                        for (int d = 0; d < embed_dim; d++) {
                            sum += emb_vec[d] * W[(f * embed_dim + d) * K + kk];
                        }
                        conv_out[t * num_filters + f] += sum;
                    }
                }
            }
            // ReLU + average pooling
            for (int f = 0; f < num_filters; f++) {
                float sum = 0.0f;
                for (int t = 0; t < L_out; t++) {
                    float val = conv_out[t * num_filters + f];
                    if (val < 0) val = 0.0f;
                    sum += val;
                }
                pool_out[pool_idx++] = sum / L_out;
            }
        }

        // Dense layer
        for (int c = 0; c < num_classes; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < total_filters; f++) {
                sum += pool_out[f] * dense_W[f * num_classes + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(conv_out); free(pool_out); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```