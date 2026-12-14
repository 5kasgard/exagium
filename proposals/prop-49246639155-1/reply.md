```hypothesis
A character-level CNN with multiple kernel sizes (2,3,4) and shared embeddings captures local n-gram patterns
while generalizing across similar contexts better than Kneser-Ney. The model uses ~24k parameters (embedding 32,
32 filters per kernel, dense to 65 classes). Expected dev accuracy >0.52 with inference cost ~10k Ir/item.
Failure: if dev accuracy ≤0.5157 or inference cost exceeds label-kn by >2×.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen via tuning split offline)
SEED = 1
E = 32                     # embedding dimension
KERNEL_SIZES = [2, 3, 4]   # convolution kernel sizes
FILTERS = 32               # filters per kernel size
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
VALID_FRAC = 0.2           # last 20% for validation (tuning split)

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
    d = X.shape[1]          # 16
    n = X.shape[0]

    # Split off validation (last 20% in file order)
    val_start = int(n * (1 - VALID_FRAC))
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (256, E)
    Emb = (rng.normal(0, 0.02, (256, E))).astype(np.float32)

    # Convolution weights: for each kernel size k: (k, E, FILTERS), bias (FILTERS,)
    ConvW = []
    ConvB = []
    total_filters = 0
    for k in KERNEL_SIZES:
        fan_in = k * E
        w = (rng.normal(0, math.sqrt(2.0 / fan_in), (k, E, FILTERS))).astype(np.float32)
        b = np.zeros(FILTERS, np.float32)
        ConvW.append(w)
        ConvB.append(b)
        total_filters += FILTERS

    # Dense layer: (total_filters, C), bias (C,)
    W_dense = (rng.normal(0, math.sqrt(2.0 / total_filters), (total_filters, C))).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [Emb] + ConvW + ConvB + [W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch, training=True):
        """Returns logits (B, C) and cache for backward."""
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        emb_out = Emb[X_batch]          # (B, d, E)

        # Convolutions + ReLU + max pooling
        pooled = []
        conv_cache = []  # store (emb_out, conv_out_pre) for each kernel
        for idx, k in enumerate(KERNEL_SIZES):
            W = ConvW[idx]
            b = ConvB[idx]
            out_len = d - k + 1
            # im2col: (B, out_len, k, E) -> (B*out_len, k*E)
            # We'll do explicit loops for clarity; could be optimized but d=16 small.
            conv_out = np.zeros((B, out_len, FILTERS), np.float32)
            for i in range(out_len):
                window = emb_out[:, i:i+k, :]          # (B, k, E)
                # (B, k, E) @ (k, E, F) -> (B, F)
                conv_out[:, i, :] = np.einsum('bke,kef->bf', window, W) + b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Max pooling over time
            pool_out = relu_out.max(axis=1)            # (B, FILTERS)
            pooled.append(pool_out)
            if training:
                conv_cache.append((emb_out, conv_out, relu_out))  # store for backward

        concat = np.concatenate(pooled, axis=1)        # (B, total_filters)
        logits = concat @ W_dense + b_dense            # (B, C)

        if training:
            cache = (emb_out, conv_cache, concat)
            return logits, cache
        return logits, None

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        # gradient of loss w.r.t logits
        grad = probs.copy()
        grad[np.arange(len(y_batch)), y_batch] -= 1.0
        grad /= len(y_batch)
        return loss, grad

    def backward(grad_logits, cache, y_batch):
        """Compute gradients for all parameters."""
        nonlocal Emb, ConvW, ConvB, W_dense, b_dense
        emb_out, conv_cache, concat = cache
        B = grad_logits.shape[0]

        # Dense layer gradients
        grad_W_dense = concat.T @ grad_logits + L2 * W_dense
        grad_b_dense = grad_logits.sum(axis=0)

        # Gradient w.r.t concat
        grad_concat = grad_logits @ W_dense.T          # (B, total_filters)

        # Split gradients per kernel
        grad_pooled = []
        start = 0
        for _ in KERNEL_SIZES:
            end = start + FILTERS
            grad_pooled.append(grad_concat[:, start:end])
            start = end

        # Initialize embedding gradient accumulator
        grad_Emb = np.zeros_like(Emb)

        # Backprop through each kernel
        for idx, k in enumerate(KERNEL_SIZES):
            grad_pool = grad_pooled[idx]               # (B, FILTERS)
            emb_out_k, conv_out_k, relu_out_k = conv_cache[idx]
            out_len = d - k + 1

            # Max pooling backward: route gradient to max positions
            grad_relu = np.zeros_like(relu_out_k)      # (B, out_len, FILTERS)
            max_idx = relu_out_k.argmax(axis=1)        # (B, FILTERS)
            for b in range(B):
                for f in range(FILTERS):
                    grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]

            # ReLU backward
            grad_conv = grad_relu * (conv_out_k > 0)

            # Convolution backward
            # grad_conv: (B, out_len, FILTERS)
            # emb_out_k: (B, d, E)
            # W: (k, E, FILTERS)
            grad_W = np.zeros_like(ConvW[idx])
            grad_b = np.zeros_like(ConvB[idx])
            grad_emb = np.zeros_like(emb_out_k)

            for i in range(out_len):
                window = emb_out_k[:, i:i+k, :]        # (B, k, E)
                # grad_W: sum over batch of (k, E, B) * (B, FILTERS) -> (k, E, FILTERS)
                # Using einsum: 'bke,bf->kef'
                grad_W += np.einsum('bke,bf->kef', window, grad_conv[:, i, :])
                grad_b += grad_conv[:, i, :].sum(axis=0)
                # grad_emb for this window
                # (B, FILTERS) @ (FILTERS, k, E) -> (B, k, E) but W is (k, E, FILTERS)
                # So: grad_emb[:, i:i+k, :] += grad_conv[:, i, :] @ W.transpose(2,0,1)? 
                # Let's do explicit: for each filter, add grad_conv * W[:,:,f]
                # Vectorized: (B, FILTERS) @ (FILTERS, k, E) -> (B, k, E)
                # W_trans = W.transpose(2,0,1)  # (FILTERS, k, E)
                # grad_emb[:, i:i+k, :] += grad_conv[:, i, :] @ W_trans
                # But we can do einsum: 'bf,fke->bke'
                grad_emb[:, i:i+k, :] += np.einsum('bf,fke->bke', grad_conv[:, i, :], ConvW[idx].transpose(2,0,1))

            grad_W += L2 * ConvW[idx]

            # Accumulate embedding gradients (emb_out_k is same for all kernels, but we sum)
            np.add.at(grad_Emb, X_batch, grad_emb)

            # Store param grads in order
            # We'll collect all grads in a list matching params order
            # params: [Emb] + ConvW + ConvB + [W_dense, b_dense]
            # So we need to return grads in that order
            # We'll build a list and return
            # But we have multiple kernels; we'll accumulate in lists
            # Let's restructure: compute all grads and return as list
            # For simplicity, we'll compute and store in a dict then assemble list.
            # We'll do it after the loop.

        # Assemble grads list
        grads = [grad_Emb]
        for idx in range(len(KERNEL_SIZES)):
            grads.append(grad_W)  # but we need per kernel; we'll recompute in loop above? Let's restructure.

        # The above loop only computes last kernel's grads. Need to store per kernel.
        # Let's rewrite backward more cleanly.

    # Rewriting backward properly:
    def backward(grad_logits, cache, X_batch):
        nonlocal Emb, ConvW, ConvB, W_dense, b_dense
        emb_out, conv_cache, concat = cache
        B = grad_logits.shape[0]

        grad_W_dense = concat.T @ grad_logits + L2 * W_dense
        grad_b_dense = grad_logits.sum(axis=0)
        grad_concat = grad_logits @ W_dense.T

        grad_pooled = []
        start = 0
        for _ in KERNEL_SIZES:
            end = start + FILTERS
            grad_pooled.append(grad_concat[:, start:end])
            start = end

        grad_Emb = np.zeros_like(Emb)
        grads_ConvW = []
        grads_ConvB = []

        for idx, k in enumerate(KERNEL_SIZES):
            grad_pool = grad_pooled[idx]
            emb_out_k, conv_out_k, relu_out_k = conv_cache[idx]
            out_len = d - k + 1

            grad_relu = np.zeros_like(relu_out_k)
            max_idx = relu_out_k.argmax(axis=1)
            for b in range(B):
                for f in range(FILTERS):
                    grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]

            grad_conv = grad_relu * (conv_out_k > 0)

            grad_W = np.zeros_like(ConvW[idx])
            grad_b = np.zeros_like(ConvB[idx])
            grad_emb = np.zeros_like(emb_out_k)

            W = ConvW[idx]
            W_trans = W.transpose(2,0,1)  # (FILTERS, k, E)

            for i in range(out_len):
                window = emb_out_k[:, i:i+k, :]
                grad_W += np.einsum('bke,bf->kef', window, grad_conv[:, i, :])
                grad_b += grad_conv[:, i, :].sum(axis=0)
                grad_emb[:, i:i+k, :] += np.einsum('bf,fke->bke', grad_conv[:, i, :], W_trans)

            grad_W += L2 * W
            np.add.at(grad_Emb, X_batch, grad_emb)

            grads_ConvW.append(grad_W)
            grads_ConvB.append(grad_b)

        grads = [grad_Emb] + grads_ConvW + grads_ConvB + [grad_W_dense, grad_b_dense]
        return grads

    # Training loop
    best_val_acc = 0.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]

            logits, cache = forward(Xb, training=True)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(grad_logits, cache, Xb)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        val_logits, _ = forward(X_val, training=False)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best params? The rule: choose settings on tuning split, then train on all train.
    # We already used tuning split for early stopping/hyperparameter selection. Now we should train on all data.
    # But we have already trained on train split only. We'll now do a final training on full data starting from best_params?
    # Simpler: we just use the best_params as final weights (they were trained on train split only).
    # However, the rule says "then train on all of train". So we should do one more training pass on full data.
    # We'll do a few epochs on full data with lower LR.
    Emb, *rest = best_params
    ConvW = rest[:len(KERNEL_SIZES)]
    ConvB = rest[len(KERNEL_SIZES):2*len(KERNEL_SIZES)]
    W_dense = rest[-2]
    b_dense = rest[-1]
    params = [Emb] + ConvW + ConvB + [W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    LR_final = LR * 0.1

    for epoch in range(5):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb, training=True)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(grad_logits, cache, Xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR_final * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Final params are in params list
    Emb, *rest = params
    ConvW = rest[:len(KERNEL_SIZES)]
    ConvB = rest[len(KERNEL_SIZES):2*len(KERNEL_SIZES)]
    W_dense = rest[-2]
    b_dense = rest[-1]

    # Write weights.bin
    # Format: magic, d, E, num_kernels, kernel_sizes..., FILTERS, C
    # Then: Emb (256*E), for each kernel: W (k*E*FILTERS), b (FILTERS), then W_dense (total_filters*C), b_dense (C)
    magic = 0x434E4E43  # 'CNNC'
    num_kernels = len(KERNEL_SIZES)
    total_filters = num_kernels * FILTERS
    header = struct.pack("<iiii", magic, d, E, num_kernels)
    for k in KERNEL_SIZES:
        header += struct.pack("<i", k)
    header += struct.pack("<ii", FILTERS, C)

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(Emb.astype("<f4").tobytes())
        for i in range(num_kernels):
            f.write(ConvW[i].astype("<f4").tobytes())
            f.write(ConvB[i].astype("<f4").tobytes())
        f.write(W_dense.astype("<f4").tobytes())
        f.write(b_dense.astype("<f4").tobytes())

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
    int32_t *hd = (int32_t *)wdata;
    if (nw < 20 || hd[0] != 0x434E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }

    int d = hd[1];          // 16
    int E = hd[2];          // embedding dim
    int num_kernels = hd[3];
    if (num_kernels <= 0 || num_kernels > 10) { fprintf(stderr, "bad num_kernels\n"); return 3; }

    int *kernel_sizes = (int *)(hd + 4);
    int FILTERS = kernel_sizes[num_kernels];
    int C = kernel_sizes[num_kernels + 1];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    // Pointers to weight data after header
    const float *ptr = (const float *)(kernel_sizes + num_kernels + 2);
    const float *Emb = ptr; ptr += 256 * E;

    const float **ConvW = malloc(num_kernels * sizeof(float*));
    const float **ConvB = malloc(num_kernels * sizeof(float*));
    for (int i = 0; i < num_kernels; i++) {
        int k = kernel_sizes[i];
        ConvW[i] = ptr; ptr += k * E * FILTERS;
        ConvB[i] = ptr; ptr += FILTERS;
    }
    const float *W_dense = ptr; ptr += num_kernels * FILTERS * C;
    const float *b_dense = ptr; ptr += C;

    // Validate total size
    long expected = (char *)ptr - (char *)wdata;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *emb_out = malloc(d * E * sizeof(float));
    float *concat = malloc(num_kernels * FILTERS * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *conv_out = malloc(16 * FILTERS * sizeof(float)); // max out_len = 15 (k=2)
    float *relu_out = malloc(16 * FILTERS * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = Emb + xi[j] * E;
            memcpy(emb_out + j * E, e, E * sizeof(float));
        }

        // Convolutions + ReLU + max pooling
        int concat_idx = 0;
        for (int ki = 0; ki < num_kernels; ki++) {
            int ksz = kernel_sizes[ki];
            const float *W = ConvW[ki];
            const float *b = ConvB[ki];
            int out_len = d - ksz + 1;

            // Initialize conv_out for this kernel
            for (int t = 0; t < out_len * FILTERS; t++) conv_out[t] = b[t % FILTERS];

            // Convolution: for each position t, each filter f
            for (int t = 0; t < out_len; t++) {
                for (int f = 0; f < FILTERS; f++) {
                    float sum = b[f];
                    for (int kk = 0; kk < ksz; kk++) {
                        const float *emb = emb_out + (t + kk) * E;
                        const float *w = W + (kk * E + 0) * FILTERS + f; // W layout: (ksz, E, FILTERS) -> index [kk][e][f] = (kk*E + e)*FILTERS + f
                        for (int e = 0; e < E; e++) {
                            sum += emb[e] * w[e * FILTERS];
                        }
                    }
                    conv_out[t * FILTERS + f] = sum;
                }
            }

            // ReLU + max pooling over time
            for (int f = 0; f < FILTERS; f++) {
                float maxv = -1e30f;
                for (int t = 0; t < out_len; t++) {
                    float v = conv_out[t * FILTERS + f];
                    if (v > 0) {
                        if (v > maxv) maxv = v;
                    } else {
                        if (0 > maxv) maxv = 0;
                    }
                }
                concat[concat_idx++] = maxv;
            }
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < num_kernels * FILTERS; f++) {
                sum += concat[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_out); free(concat); free(logits); free(conv_out); free(relu_out);
    free(ConvW); free(ConvB); free(wdata); if (x) free(x);
    return 0;
}
```